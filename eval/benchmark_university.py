"""University Daily Life Benchmark Suite for NullLLM."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from typing import Any

UNI_CASES: list[dict[str, Any]] = [
    {"name": "uni_early_8am", "turns": ["明天又是早八起不来怎么办，上课狂犯困怎么自救？"]},
    {"name": "uni_roommate_gaming", "turns": ["室友半夜两点还在开麦打游戏敲键盘，怎么沟通不撕破脸？"]},
    {"name": "uni_free_rider", "turns": ["小组作业遇到摆烂队友一直不回消息不干活怎么办？"]},
    {"name": "uni_finals_cram", "turns": ["救命！还有三天期末考试高数还没看怎么突击不挂科？"]},
    {"name": "uni_cet6_prep", "turns": ["六级裸考能过吗？最后一个月怎么冲刺听力和阅读？"]},
    {"name": "uni_budget_2000", "turns": ["在一线城市读大学每月2000生活费怎么规划才不月光？"]},
    {"name": "uni_parttime_scam", "turns": ["网上看到大学生刷单和免费学剪辑接单靠谱吗？怎么防骗？"]},
    {"name": "uni_student_tech", "turns": ["大学生买笔记本选轻薄本还是游戏本？iPad记笔记真的有用吗？"]},
    {"name": "uni_baoyan_vs_kaoyan", "turns": ["大二下现在绩点中等，保研和考研怎么规划？"]},
    {"name": "uni_email_prof", "turns": ["给大学教授发套磁信或请假邮件怎么写才礼貌规范？"]},
    {"name": "uni_pe_1000m", "turns": ["体测1000米跑不及格会影响毕业吗？两周怎么突击提分？"]},
    {"name": "uni_dorm_isolation", "turns": ["四人寝三个群感觉被宿舍孤立了融不进去怎么办？"]},
    {"name": "uni_campus_chitchat", "turns": ["今天早八加上食堂阿姨手抖，感觉自己就是个脆皮大学生"]},
    {
        "name": "uni_multiturn_coref",
        "turns": [
            "大三考研和出国留学哪个更适合普通本科生？",
            "那第一个怎么择校防压分？",
            "有什么常见避坑提醒吗？",
        ],
        "expect_coref_on_turn": 1,
    },
    {
        "name": "uni_multiturn_dorm",
        "turns": [
            "校外租房和住学校宿舍哪个更好？",
            "前者签合同要注意什么坑？",
        ],
        "expect_coref_on_turn": 1,
    },
]


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run University Daily Life benchmark.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8765")
    args = parser.parse_args()

    chat_url = f"{args.url.rstrip('/')}/api/chat"
    latencies: list[float] = []
    confs: list[float] = []
    passed = 0

    print(f"[UniBench] Testing {len(UNI_CASES)} University Daily Life scenarios on {args.url}...\n", flush=True)
    for case in UNI_CASES:
        sid = None
        hist: list[dict[str, str]] = []
        ok = True
        last_xr: dict[str, Any] = {}
        last_reply = ""

        for idx, q in enumerate(case["turns"]):
            resp = post_json(chat_url, {"session_id": sid, "message": q, "history": hist})
            sid = resp["session_id"]
            xr = resp["x_ray"]
            reply = resp["reply"]
            latencies.append(float(xr["latency_ms"]))
            confs.append(float(xr["confidence"]))
            hist.append({"role": "user", "content": q})
            hist.append({"role": "assistant", "content": reply})
            last_xr = xr
            last_reply = reply

            if xr["mode"] == "fallback":
                ok = False
            if case.get("expect_coref_on_turn") == idx and not xr["coreference_resolved"]:
                ok = False

        if ok:
            passed += 1
        tag = "PASS" if ok else "FAIL"
        preview = last_reply.replace("\n", " ")[:64]
        print(
            f"  [{tag}] {case['name']:<22} | mode={last_xr['mode']:<8} | conf={last_xr['confidence']:.2f} | "
            f"{last_xr['latency_ms']:>5.2f}ms | blocks={len(last_xr['discourse_plan'])} | {preview}...",
            flush=True,
        )

    print("\n" + "=" * 72)
    print(f"University Life Benchmark: {passed}/{len(UNI_CASES)} PASS")
    print(f"  Avg Confidence : {statistics.mean(confs):.3f}")
    print(f"  Engine p50 ms  : {statistics.median(latencies):.3f} ms")
    print("=" * 72)


if __name__ == "__main__":
    main()
