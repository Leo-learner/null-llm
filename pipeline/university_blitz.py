"""High-throughput University Daily Life Corpus Blitz via OpenCode.

Strategy:
  1. Uses `opencode/muse-ember-1.1-free` first; automatically fails over to
     `opencode-go/deepseek-v4.1-flash` when usage limits are reached.
  2. Phase A: 64 curated, deeply structured University Daily Life topics
     (10 atoms + 12-16 campus slang/synonym edges per topic -> ~640+ atoms).
  3. Phase B: Recursive domain expansion across 20 specialized campus tracks
     until BOTH models exhaust their quota (or `--max-topics` is hit).
  4. Thread-safe immediate checkpointing to `data/raw/atoms.jsonl`, `synonyms.jsonl`,
     and `progress.json` so zero generated data is ever lost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from opencode_client import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    OpenCodeClient,
    QuotaExhaustedError,
)
from schema import Atom, SynonymEdge
from synthesize import (
    ATOMS_PATH,
    RAW_DIR,
    SYNONYMS_PATH,
    load_existing_hashes,
    load_progress,
    save_progress,
)
from taxonomy import TopicSeed

# ==============================================================================
# Phase A: 64 Curated University Daily Life Core Topics
# ==============================================================================
UNIVERSITY_SEEDS: list[TopicSeed] = [
    # --- 1. 选课、绩点与学业 (Academics & Exams) ---
    TopicSeed("uni_course_selection", "大学生活/学业与选课", "大学生活/选课抢课攻略与避坑",
              ("选课", "抢课", "通识课", "水课", "给分", "绩点"),
              "覆盖大学怎么选课不踩雷、抢课手速和退补选技巧、怎么打听老师给分高不高、专业必修和公选课搭配、选到硬核课要不要退", "knowledge"),
    TopicSeed("uni_gpa_rules", "大学生活/学业与选课", "大学生活/GPA绩点计算与提分策略",
              ("GPA", "绩点", "满绩", "加权平均分", "保研绩点"),
              "覆盖4.0和5.0绩点怎么算、大一绩点低大二还能拉回来吗、高学分课和低学分课权重策略、刷分重修值不值得", "knowledge"),
    TopicSeed("uni_finals_cram", "大学生活/学业与选课", "大学生活/期末周复习与极限突击攻略",
              ("期末周", "期末考试", "复习计划", "突击", "往年真题", "不挂科"),
              "覆盖距离考试只有三天/一周怎么高效预习、怎么找往年真题和重点PPT、背诵类与计算类科目分别怎么复习、期末周通宵还是早睡", "knowledge"),
    TopicSeed("uni_math_survival", "大学生活/学业与选课", "大学生活/高数线代概率论防挂科自救",
              ("高数", "高等数学", "线性代数", "概率论", "挂科", "补考"),
              "覆盖大一高数听不懂怎么自救、推荐学习顺序与刷题方法、线代抽象概念怎么理解、真挂科了补考和重修有什么区别与影响", "knowledge"),
    TopicSeed("uni_cet46", "大学生活/学业与选课", "大学生活/英语四六级CET备考与过线技巧",
              ("四级", "六级", "CET4", "CET6", "听力", "背单词"),
              "覆盖四六级裸考能不能过、最后30天冲刺计划、听力听不懂怎么抓关键词、阅读长难句与翻译写作万能模板、六级刷高分策略", "knowledge"),
    TopicSeed("uni_ielts_toefl", "大学生活/学业与选课", "大学生活/校园备考雅思与托福对比规划",
              ("雅思", "托福", "IELTS", "TOEFL", "口语", "留学英语"),
              "覆盖大学考雅思还是托福怎么选、在校期间怎么平衡专业课和语言备考、口语和写作提分避坑、大几考出成绩最合适", "compare"),
    TopicSeed("uni_change_major", "大学生活/学业与选课", "大学生活/转专业条件准备与笔面试攻略",
              ("转专业", "大类分流", "降级转专业", "面试", "绩点门槛"),
              "覆盖大学转专业一般看什么条件、跨大类转计算机/金融怎么准备笔试面试、转专业要不要降级、转专业失败的Plan B", "knowledge"),
    TopicSeed("uni_minor_double", "大学生活/学业与选课", "大学生活/辅修与双学位值不值得读",
              ("辅修", "双学位", "微专业", "跨专业", "学分压力"),
              "覆盖辅修、双学位、微专业的区别与含金量、对保研就业出国到底有没有帮助、时间精力够不够以及常见半途而废原因", "compare"),
    TopicSeed("uni_group_project", "大学生活/学业与选课", "大学生活/小组作业分工与应对摆烂队友",
              ("小组作业", "Pre", "摆烂队友", "Free-rider", "组长", "分工"),
              "覆盖大学小组作业怎么高效分工防甩锅、遇到不回消息不干活的摆烂队友怎么沟通和留证据、要不要告诉老师、怎么当好组长", "knowledge"),
    TopicSeed("uni_presentation", "大学生活/学业与选课", "大学生活/课堂PPT制作与Pre汇报防紧张",
              ("PPT", "Pre", "课堂展示", "演讲紧张", "答辩提问"),
              "覆盖大学课堂Pre怎么做到脱稿不怯场、PPT排版简洁高级技巧、被老师当场问倒怎么体面圆场、控制演讲时间技巧", "knowledge"),
    TopicSeed("uni_paper_writing", "大学生活/学业与选课", "大学生活/课程论文写作查重与文献工具",
              ("课程论文", "知网", "查重", "降重", "Zotero", "文献检索"),
              "覆盖第一次写学术论文怎么找文献和搭框架、知网/Google Scholar检索技巧、Zotero文献管理入门、降重不毁原意的改写方法与AI检测避坑", "knowledge"),
    TopicSeed("uni_thesis_defense", "大学生活/学业与选课", "大学生活/本科毕业论文开题与答辩全流程",
              ("毕业论文", "开题报告", "毕设", "盲审", "毕业答辩"),
              "覆盖毕设怎么选题不坑自己、开题中期盲审时间线、怎么和指导老师高效推进修改、答辩PPT与常见刁钻问题应对", "knowledge"),
    TopicSeed("uni_library_study", "大学生活/学业与选课", "大学生活/图书馆自习室选址与高效自习",
              ("图书馆", "自习室", "占座", "学习效率", "宿舍学习"),
              "覆盖宿舍学习还是图书馆学习怎么选、图书馆选座技巧与文明占座规则、自习一整天怎么避免刷手机走神、通宵自习室注意事项", "compare"),
    TopicSeed("uni_early_8am", "大学生活/学业与选课", "大学生活/早八起不来与课上犯困自救",
              ("早八", "起不来", "上课犯困", "逃课", "签到", "点名"),
              "覆盖连着几天早八怎么按时起床不迟到、上午第一节课狂打瞌睡的物理提神技巧、水课怎么合理利用时间又不挂考勤", "knowledge"),

    # --- 2. 宿舍生活与室友关系 (Dorm Life & Roommates) ---
    TopicSeed("uni_dorm_schedule", "大学生活/宿舍与室友", "大学生活/宿舍作息冲突与晚睡开麦沟通",
              ("宿舍", "室友", "作息冲突", "开麦打游戏", "熬夜", "沟通"),
              "覆盖室友半夜打游戏开麦敲机械键盘怎么办、直接翻脸还是温和沟通的话术模板、制定宿舍公约技巧、什么时候该找辅导员介入", "knowledge"),
    TopicSeed("uni_dorm_noise_snore", "大学生活/宿舍与室友", "大学生活/室友打呼噜外放刷视频应对指南",
              ("打呼噜", "外放", "刷抖音", "耳塞", "降噪耳机", "睡眠"),
              "覆盖室友呼噜震天响或公放刷短视频怎么高情商提醒、实测有效的防噪耳塞/降噪耳机选择、如何在宿舍保住睡眠质量", "knowledge"),
    TopicSeed("uni_dorm_hygiene_ac", "大学生活/宿舍与室友", "大学生活/宿舍卫生值日空调温度与公共费用",
              ("宿舍卫生", "值日表", "空调温度", "水电费", "公费", "异味"),
              "覆盖宿舍垃圾没人倒怎么排值日、空调开几度吵起来怎么折中、公共饮用水/电费AA记账方式、室友不洗袜子/不洗澡怎么委婉提醒", "knowledge"),
    TopicSeed("uni_dorm_isolation", "大学生活/宿舍与室友", "大学生活/宿舍小团体被孤立与边界感调适",
              ("宿舍小团体", "被孤立", "融不进去", "边界感", "合群"),
              "覆盖4人寝3个群融不进去怎么办、室友一定要当挚友吗、如何在宿舍保持礼貌客气的「搭子关系」同时在外部建立社交圈", "knowledge"),
    TopicSeed("uni_dorm_essentials", "大学生活/宿舍与室友", "大学生活/宿舍神级好物与踩雷鸡肋清单",
              ("宿舍好物", "遮光床帘", "桌面收纳", "插排", "床上桌", "避坑"),
              "覆盖真正提升大学幸福感的宿舍神器推荐、哪些网红宿舍用品买了必吃灰、上床下桌空间最大化收纳技巧", "knowledge"),
    TopicSeed("uni_dorm_appliances", "大学生活/宿舍与室友", "大学生活/宿舍违禁电器与消防安全避坑",
              ("违禁电器", "宿管查寝", "跳闸", "吹风机", "小锅", "消防安全"),
              "覆盖大学宿舍常见限电功率与违禁电器清单、为什么不建议违规用大功率小煮锅、吹风机和电热毯怎么安全合规解决、查寝被收电器怎么处理", "knowledge"),
    TopicSeed("uni_dorm_change", "大学生活/宿舍与室友", "大学生活/申请换宿舍流程与合理理由",
              ("换宿舍", "调寝", "辅导员", "宿管", "室友矛盾"),
              "覆盖真的和室友处不下去怎么成功申请换宿舍、找辅导员沟通的正确姿势与常见审批条件、换宿舍前要评估哪些风险", "knowledge"),
    TopicSeed("uni_rent_vs_dorm", "大学生活/宿舍与室友", "大学生活/校外租房与住校宿舍深度对比",
              ("校外租房", "住宿舍", "走读申请", "租房避坑", "合租"),
              "覆盖大三大四考研/实习要不要搬出去租房、校外租房真实隐性成本与安全注意事项、学校走读审批流程与签租房合同避坑清单", "compare"),
    TopicSeed("uni_packing_freshman", "大学生活/宿舍与室友", "大学生活/大一新生开学行李与必备清单",
              ("开学清单", "新生报到", "行李打包", "被褥", "校园卡", "证件"),
              "覆盖开学必带证件与档案资料、哪些东西适合网购直接寄学校不要人肉扛、南北方气候差异穿衣与被褥准备", "knowledge"),

    # --- 3. 食堂、消费与经济独立 (Campus Food, Budget & Tech) ---
    TopicSeed("uni_budget_living", "大学生活/消费与理财", "大学生活/大学生活费合理规划1500到3000档",
              ("生活费", "省钱", "记账", "月光", "消费规划"),
              "覆盖1500元/2000元/3000元三档生活费在一二三线城市的真实分配方案、如何避免月初吃大餐月末吃土、学生党实用记账法", "knowledge"),
    TopicSeed("uni_canteen_food", "大学生活/消费与理财", "大学生活/大学食堂省钱吃法与外卖避坑",
              ("食堂", "外卖", "打饭技巧", "食品安全", "省钱吃饭"),
              "覆盖食堂怎么吃又省钱又营养、外卖满减套路和拼好饭/卫生避坑、吃腻食堂后的换口味攻略、周末和朋友聚餐AA不尴尬", "knowledge"),
    TopicSeed("uni_dorm_snacks_diet", "大学生活/消费与理财", "大学生活/大学食堂减脂餐与宿舍健康零食",
              ("食堂减脂", "宿舍零食", "夜宵", "发胖", "蛋白质"),
              "覆盖大学很容易长胖的原因、在食堂怎么精准点出高蛋白低油减脂餐、宿舍常备不发胖的解馋健康零食与冲泡饮品", "knowledge"),
    TopicSeed("uni_parttime_scam", "大学生活/消费与理财", "大学生活/大学生兼职防骗指南与高危陷阱",
              ("兼职防骗", "刷单诈骗", "培训贷", "高薪兼职", "传销", "押金"),
              "覆盖大学生最容易中招的兼职骗局（刷单、交押金、免费学剪辑/原画变培训贷、电话卡两卡犯罪）、一眼识破骗局的红线特征与被骗后维权步骤", "knowledge"),
    TopicSeed("uni_parttime_legit", "大学生活/消费与理财", "大学生活/靠谱大学兼职推荐与时间平衡",
              ("校园兼职", "家教", "勤工助学", "助教", "自媒体", "实习"),
              "覆盖真正安全且能涨经验的兼职路径（校内勤工助学/图书馆助理/科研助研/中小学家教/技能接单）、低价值体力兼职和技能型兼职对比", "compare"),
    TopicSeed("uni_scholarship_aid", "大学生活/消费与理财", "大学生活/奖学金助学金与助学贷款申请攻略",
              ("奖学金", "国奖", "国励", "助学金", "助学贷款", "综测"),
              "覆盖国家奖学金/国家励志奖学金/校奖学金评选逻辑与综测加分项、助学金申请流程与隐私保护、生源地信用助学贷款免息与还款规则", "knowledge"),
    TopicSeed("uni_student_tech", "大学生活/消费与理财", "大学生活/大学生数码选购笔记本iPad与耳机",
              ("笔记本电脑", "iPad", "平板", "降噪耳机", "MacBook", "游戏本", "教育优惠"),
              "覆盖不同专业选轻薄本/游戏本还是MacBook、iPad记笔记到底是生产力还是爱奇艺、学生教育优惠渠道与防线下电脑城被宰攻略", "compare"),
    TopicSeed("uni_campus_secondhand", "大学生活/消费与理财", "大学生活/校园二手交易课本买卖与闲鱼避坑",
              ("二手教材", "闲鱼", "毕业甩卖", "校园墙", "自行车"),
              "覆盖买二手教材省钱渠道、校园墙/表白墙买二手自行车和电子产品验货避坑、闲鱼交易防到手刀和诈骗技巧", "knowledge"),

    # --- 4. 社团、社交与情感 (Clubs, Social & Relationships) ---
    TopicSeed("uni_clubs_select", "大学生活/社交与社团", "大学生活/百团大战选社团与体面退社指南",
              ("社团", "百团大战", "社团面试", "退社", "兴趣社团"),
              "覆盖大一加几个社团最合适、兴趣类/实践类/学术类社团区别、发现社团水或者没时间怎么礼貌退社不尴尬", "knowledge"),
    TopicSeed("uni_student_union", "大学生活/社交与社团", "大学生活/学生会团委要不要进与真实利弊",
              ("学生会", "团委", "班委", "综测加分", "官僚主义", "留任"),
              "覆盖学生会和班委对保研/入党/简历到底有多大用、怎么判断所在学院学生会氛围好不好、大一进大二要不要留任部长", "compare"),
    TopicSeed("uni_make_friends", "大学生活/社交与社团", "大学生活/大学破冰交友与建立高质量人脉",
              ("交朋友", "破冰", "搭子", "社交圈", "开学社交"),
              "覆盖开学怎么自然开启聊天不尬场、什么是大学里最舒服的「学习搭子/饭搭子/运动搭子」、如何分辨值得深交的朋友和消耗型关系", "knowledge"),
    TopicSeed("uni_introvert_uni", "大学生活/社交与社团", "大学生活/社恐i人在大学如何舒服独处与社交",
              ("社恐", "i人", "独来独往", "一个人吃饭", "孤独感"),
              "覆盖在大学一个人吃饭、一个人去图书馆很奇怪吗、社恐怎么应对必须参加的集体活动、如何把独处变成高能量充电时间", "knowledge"),
    TopicSeed("uni_dating_crush", "大学生活/社交与社团", "大学生活/大学脱单恋爱观与自然追求建议",
              ("大学恋爱", "脱单", "表白", "暗恋", "约会"),
              "覆盖大学一定要谈恋爱吗、怎么自然认识异性并推进关系而不是尬聊查户口、表白时机判断与避免恋爱脑耽误学业", "knowledge"),
    TopicSeed("uni_breakup_ldr", "大学生活/社交与社团", "大学生活/校园异地恋维系与分手自我疗愈",
              ("异地恋", "分手", "失恋", "吵架", "情感疗愈"),
              "覆盖大学异地恋常见痛点与高质量陪伴技巧、在校园里分手抬头不见低头见怎么体面处理、失恋后如何快速走出内耗不耽误考试", "knowledge"),
    TopicSeed("uni_email_prof", "大学生活/社交与社团", "大学生活/给导师教授辅导员发邮件微信礼仪模板",
              ("发邮件", "导师", "辅导员", "请假", "微信礼仪", "邮件模板"),
              "覆盖给大学老师发邮件的标准标题/称呼/正文/附件命名规范、微信请假或问问题的礼貌话术、老师没回邮件隔多久催一次合适", "knowledge"),
    TopicSeed("uni_party_member", "大学生活/社交与社团", "大学生活/大学入党流程入党申请书与积极分子",
              ("入党", "入党申请书", "积极分子", "预备党员", "考公"),
              "覆盖大学入党完整时间线（递交申请书→团推优→积极分子→发展对象→预备→转正）、入党对考公选调生和就业的真实影响、常见误区", "knowledge"),

    # --- 5. 科研、竞赛、保研、考研与求职 (Growth & Future Paths) ---
    TopicSeed("uni_lab_research", "大学生活/科研与深造", "大学生活/本科进实验室科研套磁全攻略",
              ("进实验室", "本科科研", "套磁信", "课题组", "发论文"),
              "覆盖大一大二零基础怎么联系老师进课题组、套磁邮件怎么写不石沉大海、怎么避开压榨本科生的坑导师、进组后第一步该干嘛", "knowledge"),
    TopicSeed("uni_math_modeling", "大学生活/科研与深造", "大学生活/数学建模国赛美赛组队与备赛指南",
              ("数学建模", "国赛", "美赛", "MCM", "组队", "论文手"),
              "覆盖建模手/编程手/论文手三人怎么组队互补、三天三夜比赛时间分配与防崩盘技巧、常用算法模型清单与排版加分项", "knowledge"),
    TopicSeed("uni_competitions", "大学生活/科研与深造", "大学生活/大学高含金量学科竞赛盘点与避坑",
              ("竞赛", "互联网+", "挑战杯", "蓝桥杯", "ACM", "大创", "保研加分"),
              "覆盖哪些竞赛真正受保研和大厂认可、水赛花钱买奖避坑清单、大创项目怎么申报结题、文科和工科分别推荐打什么比赛", "compare"),
    TopicSeed("uni_baoyan", "大学生活/科研与深造", "大学生活/保研推免夏令营与预推免时间线",
              ("保研", "推免", "夏令营", "预推免", "排名", "背景提升"),
              "覆盖保研基本资格和排名要求、大一到大三各阶段准备重点、夏令营入营材料（简历/个人陈述/推荐信）与面试常考问题、边缘保研怎么两手准备", "knowledge"),
    TopicSeed("uni_kaoyan", "大学生活/科研与深造", "大学生活/考研择校复习时间轴与二战权衡",
              ("考研", "择校", "学硕", "专硕", "复习计划", "二战"),
              "覆盖考研要不要考与大几开始准备最合理、学硕和专硕区别、怎么收集目标院校真题报录比防压分、考研后期心态崩溃与考不上要不要二战", "compare"),
    TopicSeed("uni_study_abroad", "大学生活/科研与深造", "大学生活/本科出国留学美英港新欧规划对比",
              ("出国留学", "申请", "港新", "欧陆", "DIY", "中介避坑", "文书"),
              "覆盖美/英/港新/欧陆硕士在费用、学制、GPA和就业上的对比、DIY申请还是找留学中介怎么防坑、大一大二大三留学规划时间线", "compare"),
    TopicSeed("uni_internship", "大学生活/科研与深造", "大学生活/大学生找第一份实习与零经验简历破局",
              ("实习", "暑期实习", "简历", "零经验", "秋招", "春招", "内推"),
              "覆盖没有实习经历简历怎么写（把课程项目/竞赛/社团用STAR法则包装）、投递渠道与春招/暑期实习/秋招关键时间点、实习和上课冲突怎么协调", "knowledge"),
    TopicSeed("uni_civil_service", "大学生活/科研与深造", "大学生活/应届生考公选调生与国企秋招规划",
              ("考公", "国考", "省考", "选调生", "应届生身份", "行测", "申论"),
              "覆盖应届生身份有多宝贵以及怎么保住、国考/省考/定向选调生的报考条件与区别、大三下到秋招期间怎么安排行测申论备考", "compare"),

    # --- 6. 校园身心健康、体测与日常实务 (Health, Fitness & Admin) ---
    TopicSeed("uni_sleep_reset", "大学生活/健康与日常", "大学生活/大学熬夜通宵作息紊乱怎么倒回正常",
              ("熬夜", "作息紊乱", "生物钟", "补觉", "通宵"),
              "覆盖假期或期末后凌晨三四点才睡怎么科学倒时差、硬撑24小时不睡强行调作息为什么容易失败、宿舍环境辅助按时入睡技巧", "knowledge"),
    TopicSeed("uni_military_training", "大学生活/健康与日常", "大学生活/大学军训防晒防中暑与体能生存指南",
              ("军训", "防晒", "鞋垫", "中暑", "晒黑", "教官"),
              "覆盖军训必买实用神物（卫生巾当鞋垫/冰凉贴/防晒霜补涂/电解质水）、站军姿防晕倒技巧、晒伤后科学修复与生理期请假", "knowledge"),
    TopicSeed("uni_pe_test", "大学生活/健康与日常", "大学生活/大学体测1000米800米引体向上突击提分",
              ("体测", "1000米", "800米", "引体向上", "立定跳远", "体测不及格"),
              "覆盖体测不及格会不会影响毕业拿学位、体测前2~4周针对1000m/800m配速呼吸与引体向上零基础突破训练法、体测当天饮食热身与免测申请", "knowledge"),
    TopicSeed("uni_peer_pressure", "大学生活/健康与日常", "大学生活/同辈压力Peer Pressure与绩点内耗疏导",
              ("同辈压力", "Peer Pressure", "内卷", "内耗", "焦虑", "攀比"),
              "覆盖看到周围同学都在卷实习卷科研卷满绩极度焦虑怎么办、如何区分有效努力和表演式内卷、建立自己的节奏感", "knowledge"),
    TopicSeed("uni_lost_direction", "大学生活/健康与日常", "大学生活/大学迷茫期不知道毕业干嘛怎么办",
              ("迷茫", "没有方向", "不喜欢本专业", "摆烂", "探索"),
              "覆盖上大学后失去高考目标整天刷手机打游戏很空虚怎么办、不喜欢自己专业怎么低成本试错探索新方向、大一大二大三的破局行动清单", "knowledge"),
    TopicSeed("uni_campus_mental", "大学生活/健康与日常", "大学生活/高校心理咨询中心预约与隐私科普",
              ("心理咨询", "情绪低落", "抑郁", "失眠", "隐私保密", "求助"),
              "覆盖大学免费心理咨询中心怎么预约、去咨询会不会记入档案或通知家长（保密原则与例外）、什么时候该去医院精神心理科", "knowledge"),
    TopicSeed("uni_clinic_insurance", "大学生活/健康与日常", "大学生活/宿舍生病校医院就诊与大学生医保报销",
              ("校医院", "大学生医保", "报销", "转诊", "感冒发烧", "常备药"),
              "覆盖宿舍感冒发烧肠胃炎怎么处理与常备药箱清单、大学生医保在校医院和校外三甲医院怎么转诊报销、半夜突发急症怎么求助", "knowledge"),
    TopicSeed("uni_campus_network", "大学生活/健康与日常", "大学生活/校园网选套餐路由器与校内实用技巧",
              ("校园网", "宽带", "路由器", "打印", "快递", "电动车"),
              "覆盖新生办校园卡手机套餐避坑指南、宿舍校园网限设备数/断网怎么合法优化、校内低价打印/取快递/买二手电动车注意事项", "knowledge"),

    # --- 7. 高频校园拟人闲聊与情绪共鸣 (Campus Chitchat & Slang) ---
    TopicSeed("uni_chat_8am_canteen", "大学生活/校园闲聊", "大学生活/早八吐槽与食堂饭菜日常闲聊",
              ("早八", "不想上课", "食堂难吃", "困死了", "摸鱼"),
              "覆盖大学生日常吐槽「明天又是早八救命」「食堂阿姨手抖」「不知道今天吃啥」「下雨天好不想去上课」等高共鸣轻松幽默对话", "chitchat"),
    TopicSeed("uni_chat_exam_panic", "大学生活/校园闲聊", "大学生活/期末破防挂科安慰与查分紧张",
              ("期末破防", "要挂科了", "查分", "四六级查分", "抢课崩溃"),
              "覆盖大学生崩溃吐槽「要挂科了救命」「预习不完了」「四六级明天出分好慌」「选课系统又崩了抢不到课」等温暖带点幽默的安慰与打气", "chitchat"),
    TopicSeed("uni_chat_weekend_holiday", "大学生活/校园闲聊", "大学生活/周末摸鱼假期返校与毕业季情绪",
              ("周末干嘛", "放假", "返校焦虑", "毕业季", "宿舍无聊"),
              "覆盖「周末在宿舍好无聊干点啥」「快开学了不想返校」「快毕业了好舍不得室友和学校」「军训晒成炭了」等校园日常闲聊", "chitchat"),
    TopicSeed("uni_chat_major_memes", "大学生活/校园闲聊", "大学生活/大学生专业日常吐槽与校园梗",
              ("大学生", "脆皮大学生", "清澈的愚蠢", "特种兵旅游", "早C晚A"),
              "覆盖接住大学生高频流行梗（脆皮大学生、周末特种兵旅游、清澈的愚蠢、大学生活图鉴、宿舍卧谈会）的自然风趣闲聊", "chitchat"),

    # --- 8. 特色进阶与校园生活场景 (Extended Everyday Campus Scenarios) ---
    TopicSeed("uni_dorm_workout", "大学生活/健康与日常", "大学生活/大学操场夜跑校园健身房与宿舍徒手练",
              ("夜跑", "校园健身房", "宿舍健身", "体态", "减肥"),
              "覆盖新手在大学操场跑步怎么不伤膝盖、学校健身房怎么克服社恐入门、空间很小的宿舍怎么用瑜伽垫静音锻炼", "knowledge"),
    TopicSeed("uni_weekend_travel", "大学生活/健康与日常", "大学生活/大学生穷游特种兵旅游与学生证优惠",
              ("大学生旅游", "特种兵旅游", "学生证半价", "火车票学生优惠", "穷游"),
              "覆盖12306学生火车票优惠次数与资质核验、学生证景区半价攻略、周末穷游避坑（青旅安全/体力分配/预算控制）", "knowledge"),
    TopicSeed("uni_holiday_plan", "大学生活/学业与选课", "大学生活/寒暑假两个月怎么过才不荒废",
              ("寒假", "暑假", "考驾照", "社会实践", "弯道超车"),
              "覆盖大一大二大三寒暑假分别最值得做什么（考驾照/学技能/三下乡实践/提前实习/陪家人）、怎么避免在家躺平刷两个月手机", "knowledge"),
    TopicSeed("uni_driving_license", "大学生活/健康与日常", "大学生活/大学生考驾照C1C2对比与防坑指南",
              ("考驾照", "驾校", "C1", "C2", "科目二", "科目三"),
              "覆盖大学期间什么时候考驾照最划算、C1手动挡和C2自动挡怎么选、选驾校防隐形收费坑和被教练骂心态调整", "compare"),
    TopicSeed("uni_ai_study_tools", "大学生活/学业与选课", "大学生活/大学生合规用AI辅助学习与防学术不端",
              ("AI学习", "学术不端", "AIGC检测", "辅助学习", "效率工具"),
              "覆盖大学生怎么用AI当私教拆解晦涩教材、写代码报错调试、润色英文，同时守住学术诚信红线不被判AI代写", "knowledge"),
]

# ==============================================================================
# Phase B: 20 Recursive Expansion Tracks (used after Phase A to push quota limit)
# ==============================================================================
EXPANSION_TRACKS: list[str] = [
    "计算机与软件工程专业大学生的日常学习、实验课、代码作业、开源与刷题生活",
    "经管金融商科类大学生的日常考证(CPA/CFA/初级会计)、商赛、案例分析与实习生活",
    "医学生与药学护理大学生的日常背书、解剖实验、见习规培与抗压生活",
    "法学与新闻传播文科类大学生的日常法考准备、阅读写作、采编实践与辩论生活",
    "师范类与教育学大学生的日常教资考试、试讲说课、微格教学与实习支教生活",
    "理工科（机械/电子/土木/化工/材料/物理）大学生的实验报告、画图CAD/电路板、金工实习与竞赛生活",
    "艺术设计/音乐/传媒大学生的作品集制作、熬夜赶图、器材省钱与接单日常",
    "大一新生入学第一个月的适应难题、防骗、时间自由失控与角色转换",
    "大二承上启下期的分流、挂科补救、确定保研/考研/就业路线与能力积累",
    "大三关键冲刺期的暑期实习、科研产出、夏令营套磁与时间高压管理",
    "大四毕业季的租房过渡、五险一金/档案户口迁转、毕业旅行、散伙饭与职场衔接",
    "大学生宿舍生活细节与DIY（宿舍收纳改造、防潮防虫、洗衣服晾衣、外卖拼单、宿舍卧谈）",
    "大学生校园美食、奶茶咖啡省钱、夜宵文化与健康饮食实操",
    "大学生日常英语提升、口语练习、外刊阅读、四六级/专四专八/考研英语细节",
    "大学生高效数码工作流（Notion/Obsidian记笔记、平板无纸化学习、Linux/Git入门、文件备份）",
    "大学生校园运动兴趣（篮球/羽毛球/乒乓球/游泳/骑行/飞盘/街舞社团入门）",
    "大学生副业与校园轻创业（自媒体小红书B站、校园代理、摄影约拍、家教口碑经营与防坑）",
    "大学生情感、家庭沟通与独立人格（向父母要生活费/报喜不报忧/职业分歧沟通/原生家庭边界）",
    "大学生国际交流与交换生生活（校际交换、暑校、海外生活适应、跨文化社交与语言关）",
    "大学生校园突发事件与实用生活技能（丢校园卡身份证补办、快递丢失维权、租房退押金、基础法律维权）",
]


def build_university_prompt(seed: TopicSeed, atoms_per_topic: int = 10) -> str:
    if seed.kind == "chitchat":
        role_guide = (
            "以 `chitchat` 角色为主（可配 1~2 条 `hook` 或 `example`），"
            "回复必须接地气、像懂大学生的聪明学长/好友在聊天，温暖风趣、懂校园梗，绝不说教、不用客服腔。"
        )
    elif seed.kind == "compare":
        role_guide = (
            "均衡覆盖 `hook`（一句话结论）、`compare`（多维度硬核对比，可2条）、`core`（底层逻辑）、"
            "`steps`（决策与实操步骤）、`example`（真实校园案例/场景）、`caveat`（避坑与常见误区）。"
        )
    else:
        role_guide = (
            "均衡覆盖 `hook`（一句话直击痛点）、`core`（核心原理/内幕，可2条）、`steps`（具体可执行步骤，可2条）、"
            "`example`（具体校园案例或可直接复制的话术模板）、`caveat`（血泪避坑与边界条件）。"
        )

    return f"""你是 NullLLM（纯数据驱动、零推理大模型的类生成式对话引擎）的「大学日常生活」超密语料合成专家。
请围绕以下大学生真实高频场景，生成极高信息密度、高度口语化召回、可自由拼装的原子知识块与校园同义词映射。

【主题信息】
- 领域：{seed.domain}
- 主题：{seed.topic}
- 核心实体：{", ".join(seed.entities)}
- 覆盖重点：{seed.focus}

【严格质量要求】
1. 生成正好 {atoms_per_topic} 条 `atoms`。
2. {role_guide}
3. 每条 atom 的 `queries` 必须给出 **7~10 个极度贴近真实大学生的自然问法**，包含：
   - 宿舍/校园口语大白话（如“救命”“急问”“怎么破”“值不值”“劝退吗”）
   - 简短关键词问法、具体场景带情绪问法、以及 1 条英文问法。
4. 每条 atom 的 `content` 必须干货满满、自然流畅像顶级 AI 回答（120~260字），可以包含具体数字、可直接复制的话术或清单，且**既能独立成段，也能与其他 role 无缝拼接**。
5. 每条 atom 提供 2~3 条自然真实的 `followups`（大学生最可能紧接着追问的下一句）。
6. 生成 10~15 条 `synonyms`（校园黑话/简称/口语词/中英词 -> 标准词），如“早八→上午第一节课/早课”“水课→通识选修课/轻松课程”“Pre→课堂展示/PPT汇报”。

【输出格式】
严格只输出一个合法 JSON 对象（不要 Markdown 代码块标记、不要任何前后解释）：
{{
  "atoms": [
    {{
      "topic": "{seed.topic}",
      "entities": ["实体1", "实体2"],
      "intent": "explain | howto | compare | advice | example | troubleshoot | opinion | chitchat",
      "role": "hook | core | steps | compare | example | caveat | chitchat",
      "queries": ["真实问法1", "口语问法2", "关键词3", "english query", "..."],
      "content": "高密度、自然流畅、接地气的正文内容",
      "followups": ["自然追问1", "自然追问2"],
      "related_entities": ["相关实体1", "相关实体2"],
      "lang": "zh",
      "quality": 0.95
    }}
  ],
  "synonyms": [
    {{
      "term": "校园口语或简称",
      "expansions": ["标准词1", "标准词2"],
      "weight": 0.8,
      "kind": "colloquial | synonym | bilingual | hypernym"
    }}
  ]
}}"""


def expand_campus_track(track_desc: str, round_idx: int, count: int, client: OpenCodeClient) -> list[TopicSeed]:
    prompt = f"""你是「中国高校大学日常生活百科」知识图谱规划师。
请围绕以下细分方向，规划 {count} 个大学生最常搜索、最真实具体、互不重复的日常问答子主题：
方向：{track_desc}

严格只输出合法 JSON 数组（不要 Markdown 围栏，不要多余说明），每个元素包含：
- id: 唯一英文下划线短 ID（必须以 `uni_exp_r{round_idx}_` 开头）
- domain: "大学生活/进阶专题"
- topic: "大学生活/具体简洁主题名"
- entities: 4~6 个核心实体词列表
- focus: 一句话说明应覆盖的真实痛点、对比维度、实操步骤或话术模板
- kind: "knowledge" 或 "compare" 或 "chitchat"
"""
    data, model_used = client.generate_json(prompt, retries=2)
    print(f"[Blitz/Expand] Round {round_idx} -> generated {len(data)} subtopics via {model_used}", flush=True)
    seeds: list[TopicSeed] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id", f"uni_exp_r{round_idx}_{i}")).strip()
        if not sid.startswith(f"uni_exp_r{round_idx}_"):
            sid = f"uni_exp_r{round_idx}_{sid}"
        seeds.append(
            TopicSeed(
                id=sid,
                domain=str(item.get("domain", "大学生活/进阶专题")).strip(),
                topic=str(item.get("topic", f"大学生活/专题{round_idx}_{i}")).strip(),
                entities=tuple(str(x).strip() for x in item.get("entities", []) if str(x).strip()),
                focus=str(item.get("focus", track_desc)).strip(),
                kind=str(item.get("kind", "knowledge")).strip(),
            )
        )
    return seeds


def run_batch(
    seeds: list[TopicSeed],
    client: OpenCodeClient,
    workers: int,
    atoms_per_topic: int,
    progress: dict[str, Any],
    completed: set[str],
    seen_hashes: set[str],
    io_lock: threading.Lock,
    t0: float,
) -> tuple[int, int, bool]:
    """Run a batch of TopicSeeds concurrently. Returns (added_atoms, added_syns, quota_exhausted)."""
    todo = [s for s in seeds if s.id not in completed]
    if not todo:
        return 0, 0, False

    added_atoms = 0
    added_syns = 0
    exhausted = False

    def process_one(seed: TopicSeed) -> tuple[TopicSeed, list[dict[str, Any]], list[dict[str, Any]], str]:
        prompt = build_university_prompt(seed, atoms_per_topic=atoms_per_topic)
        payload, model_used = client.generate_json(prompt, retries=2)
        if isinstance(payload, list):
            return seed, payload, [], model_used
        if isinstance(payload, dict):
            return seed, payload.get("atoms", []), payload.get("synonyms", []), model_used
        raise ValueError(f"Unexpected payload type: {type(payload)}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(process_one, seed): seed for seed in todo}
        done_count = 0
        for fut in as_completed(future_map):
            seed = future_map[fut]
            done_count += 1
            try:
                _, raw_atoms, raw_syns, model_used = fut.result()
            except QuotaExhaustedError as qerr:
                exhausted = True
                print(f"[Blitz] QUOTA EXHAUSTED on {seed.id}: {qerr}", flush=True)
                continue
            except Exception as exc:
                print(f"[Blitz] [{done_count}/{len(todo)}] FAILED {seed.id}: {exc}", file=sys.stderr, flush=True)
                continue

            with io_lock:
                topic_atoms = 0
                with ATOMS_PATH.open("a", encoding="utf-8") as af:
                    for raw in raw_atoms:
                        next_id = int(progress.get("next_atom_id", 1))
                        atom = Atom.from_raw(raw, atom_id=next_id, source_model=model_used)
                        if atom is None:
                            continue
                        h = hashlib.md5(atom.content.encode("utf-8")).hexdigest()
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        af.write(json.dumps(atom.to_dict(), ensure_ascii=False) + "\n")
                        progress["next_atom_id"] = next_id + 1
                        topic_atoms += 1
                        added_atoms += 1

                topic_syns = 0
                with SYNONYMS_PATH.open("a", encoding="utf-8") as sf:
                    for raw_s in raw_syns:
                        if not isinstance(raw_s, dict):
                            continue
                        term = str(raw_s.get("term", "")).strip()
                        exps = [str(x).strip() for x in raw_s.get("expansions", []) if str(x).strip()]
                        if not term or not exps:
                            continue
                        edge = SynonymEdge(
                            term=term,
                            expansions=exps,
                            weight=float(raw_s.get("weight", 0.78)),
                            kind=str(raw_s.get("kind", "colloquial")),
                        )
                        sf.write(json.dumps(edge.to_dict(), ensure_ascii=False) + "\n")
                        topic_syns += 1
                        added_syns += 1

                if topic_atoms > 0:
                    completed.add(seed.id)
                    progress["completed_ids"] = sorted(completed)
                    save_progress(progress)

                elapsed = time.time() - t0
                total_atoms_now = int(progress.get("next_atom_id", 1)) - 1
                print(
                    f"[Blitz] [{done_count}/{len(todo)}] {seed.id} -> +{topic_atoms} atoms, +{topic_syns} syns "
                    f"| total={total_atoms_now} | model={model_used} | {elapsed:.0f}s",
                    flush=True,
                )

    return added_atoms, added_syns, exhausted or client.all_exhausted


def main() -> None:
    parser = argparse.ArgumentParser(description="University Daily Life Corpus Blitz via OpenCode.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent OpenCode calls")
    parser.add_argument("--atoms-per-topic", type=int, default=10, help="Atoms generated per topic")
    parser.add_argument("--max-expansion-rounds", type=int, default=20, help="Max Phase B expansion tracks (0 to skip)")
    parser.add_argument("--subtopics-per-round", type=int, default=10, help="Subtopics per Phase B track")
    parser.add_argument("--primary-model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", type=str, default=DEFAULT_FALLBACK_MODEL)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    progress = load_progress()
    completed = set(progress.get("completed_ids", []))
    seen_hashes = load_existing_hashes()
    io_lock = threading.Lock()
    t0 = time.time()

    client = OpenCodeClient(
        primary_model=args.primary_model,
        fallback_model=args.fallback_model,
        timeout_seconds=210,
        max_primary_consecutive_errors=2,
    )

    print(
        f"[Blitz] Starting University Daily Life Corpus Blitz!\n"
        f"  Primary : {client.primary_model}\n"
        f"  Fallback: {client.fallback_model}\n"
        f"  Workers : {args.workers} | Atoms/Topic: {args.atoms_per_topic}\n"
        f"  Phase A : {len(UNIVERSITY_SEEDS)} curated topics\n"
        f"  Phase B : up to {args.max_expansion_rounds} expansion tracks x {args.subtopics_per_round} subtopics",
        flush=True,
    )

    total_added_atoms = 0
    total_added_syns = 0

    # --- Phase A: 64 curated core university topics ---
    a_atoms, a_syns, exhausted = run_batch(
        seeds=UNIVERSITY_SEEDS,
        client=client,
        workers=args.workers,
        atoms_per_topic=args.atoms_per_topic,
        progress=progress,
        completed=completed,
        seen_hashes=seen_hashes,
        io_lock=io_lock,
        t0=t0,
    )
    total_added_atoms += a_atoms
    total_added_syns += a_syns

    # --- Phase B: Recursive campus track expansion until quota exhausted ---
    if not exhausted and args.max_expansion_rounds > 0:
        done_tracks = set(progress.get("completed_tracks", []))
        for r_idx, track in enumerate(EXPANSION_TRACKS[: args.max_expansion_rounds], start=1):
            if exhausted or client.all_exhausted:
                break
            track_key = f"track_{r_idx}"
            if track_key in done_tracks:
                continue
            print(f"\n[Blitz] === Phase B Track {r_idx}/{args.max_expansion_rounds}: {track} ===", flush=True)
            try:
                sub_seeds = expand_campus_track(track, r_idx, args.subtopics_per_round, client)
            except QuotaExhaustedError as qerr:
                print(f"[Blitz] QUOTA EXHAUSTED during expansion: {qerr}", flush=True)
                exhausted = True
                break
            except Exception as exc:
                print(f"[Blitz] Track {r_idx} expansion failed: {exc}", file=sys.stderr, flush=True)
                continue

            b_atoms, b_syns, exhausted = run_batch(
                seeds=sub_seeds,
                client=client,
                workers=args.workers,
                atoms_per_topic=args.atoms_per_topic,
                progress=progress,
                completed=completed,
                seen_hashes=seen_hashes,
                io_lock=io_lock,
                t0=t0,
            )
            total_added_atoms += b_atoms
            total_added_syns += b_syns

            if not exhausted:
                with io_lock:
                    done_tracks.add(track_key)
                    progress["completed_tracks"] = sorted(done_tracks)
                    save_progress(progress)

    final_total = int(progress.get("next_atom_id", 1)) - 1
    summary = {
        "added_atoms_this_run": total_added_atoms,
        "added_synonyms_this_run": total_added_syns,
        "total_corpus_atoms": final_total,
        "calls_by_model": client.stats.calls_by_model,
        "failures_by_model": client.stats.failures_by_model,
        "fallback_triggered": client.stats.fallback_triggered,
        "fallback_reason": client.stats.fallback_reason,
        "all_quota_exhausted": exhausted or client.all_exhausted,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    print(f"\n[Blitz] FINISHED: {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
