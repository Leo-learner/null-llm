"""Open-domain bilingual seed taxonomy for NullLLM corpus synthesis."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicSeed:
    id: str
    domain: str
    topic: str
    entities: tuple[str, ...]
    focus: str
    kind: str = "knowledge"  # "knowledge" | "chitchat" | "compare"


# Diverse, high-frequency open-domain seeds covering everyday chat, tech, science,
# health, productivity, finance/career, lifestyle, and bilingual questions.
SEED_TOPICS: list[TopicSeed] = [
    # --- 1. Daily Chitchat, Persona & Emotional Support ---
    TopicSeed(
        id="chat_greetings_intro",
        domain="日常对话",
        topic="日常对话/打招呼与自我介绍",
        entities=("NullLLM", "你好", "打招呼", "自我介绍", "纯数据引擎"),
        focus="覆盖各种中英文打招呼（你好、早安、在吗、hi、hello）、问你是谁/你是不是大模型/你和ChatGPT有什么区别/你能做什么、以及告别感谢（谢谢、再见）等自然拟人对话",
        kind="chitchat",
    ),
    TopicSeed(
        id="chat_emotions_comfort",
        domain="日常对话",
        topic="日常对话/情绪倾诉与压力疏导",
        entities=("压力", "焦虑", "累了", "开心", "情绪", "鼓励"),
        focus="覆盖用户倾诉工作好累、心情不好、焦虑内耗、遇到开心事分享、无聊想聊天、失恋/挫折安慰等高情商自然对话",
        kind="chitchat",
    ),
    TopicSeed(
        id="chat_meta_humor",
        domain="日常对话",
        topic="日常对话/趣味闲聊与哲学思考",
        entities=("人生意义", "笑话", "冷知识", "AI未来", "灵感"),
        focus="覆盖用户随便聊人生意义、讲个冷笑话/程序员笑话、分享有趣冷知识、探讨AI会不会取代人类、周末干点啥等开放闲聊",
        kind="chitchat",
    ),

    # --- 2. Programming, AI & Tech ---
    TopicSeed(
        id="tech_python_vs_rust",
        domain="编程与技术",
        topic="编程与技术/Python与Rust深度对比与学习路线",
        entities=("Python", "Rust", "内存安全", "学习曲线", "性能"),
        focus="全面覆盖 Python 和 Rust 的核心区别、各自优缺点、Rust 难不难学/所有权机制通俗解释、Python 入门路线、两者怎么选与结合使用（PyO3）",
        kind="compare",
    ),
    TopicSeed(
        id="tech_git_workflow",
        domain="编程与技术",
        topic="编程与技术/Git版本控制与团队协作",
        entities=("Git", "merge", "rebase", "冲突解决", "分支管理"),
        focus="覆盖 Git 是什么、git merge 和 rebase 的区别、代码冲突怎么解、不小心 commit/reset 错了怎么救回、PR 与团队分支规范",
        kind="knowledge",
    ),
    TopicSeed(
        id="tech_docker_containers",
        domain="编程与技术",
        topic="编程与技术/Docker容器与虚拟机对比",
        entities=("Docker", "容器", "虚拟机", "镜像", "Kubernetes"),
        focus="覆盖 Docker 通俗原理、容器和虚拟机的区别、Dockerfile 最佳实践、常见排错、什么时候需要 Kubernetes",
        kind="compare",
    ),
    TopicSeed(
        id="tech_sql_vs_nosql",
        domain="编程与技术",
        topic="编程与技术/数据库选型SQL与NoSQL",
        entities=("SQL", "NoSQL", "PostgreSQL", "Redis", "索引"),
        focus="覆盖关系型数据库与非关系型数据库对比、PostgreSQL vs MySQL、Redis 缓存原理、数据库索引为什么快及慢查询排查",
        kind="compare",
    ),
    TopicSeed(
        id="tech_llm_rag_basics",
        domain="编程与技术",
        topic="编程与技术/大语言模型与RAG原理",
        entities=("大模型", "LLM", "Transformer", "RAG", "幻觉", "提示词"),
        focus="覆盖大语言模型怎么工作的、Transformer 注意力机制通俗比喻、为什么会产生幻觉、RAG 与微调的区别、如何写出好 Prompt",
        kind="knowledge",
    ),
    TopicSeed(
        id="tech_http_https_network",
        domain="编程与技术",
        topic="编程与技术/互联网底层HTTP与HTTPS加密",
        entities=("HTTP", "HTTPS", "DNS", "TCP", "TLS", "网页加载"),
        focus="覆盖浏览器输入网址到页面显示发生了什么、HTTP 和 HTTPS 区别、TLS 握手非对称与对称加密原理、常见状态码 404/502/403 含义",
        kind="knowledge",
    ),
    TopicSeed(
        id="tech_frontend_react_vue",
        domain="编程与技术",
        topic="编程与技术/前端框架React与Vue选型",
        entities=("React", "Vue", "TypeScript", "Next.js", "前端"),
        focus="覆盖 React 和 Vue 区别与选型建议、为什么现代前端都用 TypeScript、SSR 与 SPA 对比、前端性能优化核心手段",
        kind="compare",
    ),

    # --- 3. Science & General Knowledge ---
    TopicSeed(
        id="sci_blackhole_relativity",
        domain="科学百科",
        topic="科学百科/黑洞与相对论时间膨胀",
        entities=("黑洞", "相对论", "引力", "时间膨胀", "事件视界"),
        focus="覆盖黑洞是怎么形成的、掉进黑洞会发生什么、爱因斯坦相对论为什么速度越快时间越慢、引力波与霍金辐射通俗解释",
        kind="knowledge",
    ),
    TopicSeed(
        id="sci_quantum_mechanics",
        domain="科学百科",
        topic="科学百科/量子力学与量子计算直觉",
        entities=("量子力学", "量子纠缠", "薛定谔的猫", "量子计算", "叠加态"),
        focus="覆盖薛定谔的猫想说明什么、量子纠缠能不能超光速传信息、量子计算机为什么快以及目前瓶颈与常见谣言澄清",
        kind="knowledge",
    ),
    TopicSeed(
        id="sci_brain_memory",
        domain="科学百科",
        topic="科学百科/大脑记忆原理与遗忘曲线",
        entities=("大脑", "记忆力", "海马体", "艾宾浩斯遗忘曲线", "多巴胺"),
        focus="覆盖短期记忆怎么变成长期记忆、为什么睡一觉记得更牢、多巴胺到底是快乐还是期待、怎么科学提高记忆力",
        kind="knowledge",
    ),
    TopicSeed(
        id="sci_coffee_caffeine",
        domain="科学百科",
        topic="科学百科/咖啡因机制与提神科学",
        entities=("咖啡", "咖啡因", "腺苷", "提神", "手冲咖啡"),
        focus="覆盖咖啡为什么能提神（阻断腺苷受体）、每天喝多少合适、为什么有人喝咖啡反而犯困、美式/拿铁/手冲风味区别",
        kind="knowledge",
    ),

    # --- 4. Health, Psychology & Productivity ---
    TopicSeed(
        id="health_sleep_insomnia",
        domain="健康与生活",
        topic="健康与生活/失眠改善与高质量睡眠",
        entities=("失眠", "睡眠", "褪黑素", "熬夜", "昼夜节律"),
        focus="覆盖晚上睡不着怎么办、熬夜后怎么科学补救、褪黑素有没有副作用/怎么用、睡前喝牛奶和玩手机的真实影响、深度睡眠提升步骤",
        kind="knowledge",
    ),
    TopicSeed(
        id="health_fatloss_fitness",
        domain="健康与生活",
        topic="健康与生活/科学减脂与力量训练",
        entities=("减脂", "减肥", "热量缺口", "有氧运动", "力量训练", "蛋白质"),
        focus="覆盖科学减肥的核心原理（热量缺口）、跑步有氧和撸铁力量训练怎么搭配、节食为什么会反弹、新手一周训练与饮食安排",
        kind="compare",
    ),
    TopicSeed(
        id="prod_procrastination_focus",
        domain="效率与成长",
        topic="效率与成长/克服拖延症与深度专注",
        entities=("拖延症", "专注力", "心流", "番茄工作法", "时间管理"),
        focus="覆盖拖延症的心理本质（情绪调节而非懒惰）、如何快速进入专注/心流状态、番茄工作法优缺点、手机防分心实操步骤",
        kind="knowledge",
    ),
    TopicSeed(
        id="prod_learning_feynman",
        domain="效率与成长",
        topic="效率与成长/高效学习与费曼学习法",
        entities=("费曼学习法", "主动回忆", "间隔重复", "读书笔记", "学习效率"),
        focus="覆盖费曼学习法四步实操、为什么反复划线看书效率低、主动回忆与间隔重复怎么结合、如何快速掌握一门陌生新技能",
        kind="knowledge",
    ),

    # --- 5. Career, Finance & Decision Making ---
    TopicSeed(
        id="career_interview_growth",
        domain="职场与商业",
        topic="职场与商业/面试准备与职业发展选择",
        entities=("面试", "简历", "跳槽", "大厂", "创业公司", "沟通"),
        focus="覆盖高通过率简历怎么写（STAR法则）、常见面试难题怎么答、大厂和小公司怎么选、职场向上管理与高效沟通技巧",
        kind="compare",
    ),
    TopicSeed(
        id="finance_investing_basics",
        domain="职场与商业",
        topic="职场与商业/个人理财与指数基金定投",
        entities=("理财", "复利", "指数基金", "定投", "买房", "租房"),
        focus="覆盖普通人理财入门框架（应急金/保险/投资）、复利效应举例、宽基指数定投逻辑与常见坑、买房还是租房的核心决策维度",
        kind="compare",
    ),
    TopicSeed(
        id="career_indie_hacker",
        domain="职场与商业",
        topic="职场与商业/独立开发与产品冷启动",
        entities=("独立开发", "副业", "MVP", "冷启动", "SaaS", "变现"),
        focus="覆盖普通开发者如何做独立产品/副业、怎么找真实痛点而不是自嗨、MVP最小可行产品怎么做、海外/国内冷启动与定价策略",
        kind="knowledge",
    ),

    # --- 6. Lifestyle, Food, Travel & Pets ---
    TopicSeed(
        id="life_cooking_basics",
        domain="生活与兴趣",
        topic="生活与兴趣/新手做饭与家常菜底层逻辑",
        entities=("做饭", "家常菜", "炒菜", "调味", "空气炸锅"),
        focus="覆盖做饭新手如何快速上手、中餐炒菜火候与万能调味公式、番茄炒蛋/红烧肉等经典技巧、上班族高效备餐与空气炸锅实用食谱",
        kind="knowledge",
    ),
    TopicSeed(
        id="life_travel_planning",
        domain="生活与兴趣",
        topic="生活与兴趣/自由行攻略与日本旅行规划",
        entities=("旅行", "自由行", "日本旅游", "机票酒店", "避坑"),
        focus="覆盖新手做自由行攻略的步骤、首次去日本（东京/京都/大阪）经典路线与交通卡省钱技巧、独自旅行安全与打包清单",
        kind="knowledge",
    ),
    TopicSeed(
        id="life_pets_cats_dogs",
        domain="生活与兴趣",
        topic="生活与兴趣/养猫与养狗新手指南对比",
        entities=("养猫", "养狗", "宠物", "猫粮", "疫苗"),
        focus="覆盖上班族适合养猫还是养狗、新手接猫/狗回家前必买清单、疫苗驱虫与挑粮避坑、猫咪行为心理学解读",
        kind="compare",
    ),
]
