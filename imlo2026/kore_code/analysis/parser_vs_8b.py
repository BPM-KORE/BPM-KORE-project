"""ParSeR 공개 결과 대 우리 8B 두 모델(전문가 질문, 같은 226문항). 정답 '항' 단위로 맞춤. 사후 참고 비교."""
import os
import json, re, random
B=os.environ.get("KORE_DIR", "KORE_brev")
KB=json.load(open(f"{B}/_session/secret/koblex_rebuilt.json",encoding="utf-8")); SP=json.load(open(f"{B}/_session/secret/koblex_split.json"))
R=json.load(open(f"{B}/results/20261121_0617/result.json",encoding="utf-8"))
n=lambda s: re.sub(r"\s+","",s)
out=[]
def P(s): print(s); out.append(s)
par={}
for name in ("qwen_8b","qwen32b","exaone_32b","gpt4o"):
    L=[json.loads(l) for l in open(f"{B}/_session/ext/KoBLEX/results/parser_{name}.jsonl",encoding="utf-8")]
    par[name]={o["kid"]:(sum(1 for g in o["gold_hier"] if any(n(c).startswith(n(g)) for c in r["answers"][0].get("comb",[])))/len(o["gold_hier"]), len(r["answers"][0].get("comb",[]))) for o,r in zip(KB,L)}
ours={}
for o in KB:
    sc=R["qrr8"]["kexp"][o["kid"]]; rk=sorted(sc,key=lambda d:-sc[d]); g=set(map(str,o["gold_uid"]))
    ours[o["kid"]]={k:len(g&set(rk[:k]))/len(g) for k in (2,10)}
for lab,qs in (("전체 226",[o["kid"] for o in KB]),("시험 반 113",[o["kid"] for o in KB if SP[o["kid"]]=="test"])):
    P(f"-- 전문가 질문, {lab}, 정답 항을 찾은 비율")
    for name in par: P(f"   ParSeR({name}) 고른 조문 평균 {sum(par[name][q][1] for q in qs)/len(qs):.1f}개: {sum(par[name][q][0] for q in qs)/len(qs):.3f}")
    P(f"   8B 두 모델(임베딩 상위 20→8B 재순위) 상위 2: {sum(ours[q][2] for q in qs)/len(qs):.3f}, 상위 10: {sum(ours[q][10] for q in qs)/len(qs):.3f}")
    d=[ours[q][2]-par['gpt4o'][q][0] for q in qs]; rng=random.Random(0); bs=sorted(sum(d[rng.randrange(len(d))] for _ in d)/len(d) for _ in range(5000))
    P(f"   8B 상위 2 − ParSeR(gpt4o): {sum(d)/len(d):+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]")
    d=[ours[q][2]-par['qwen_8b'][q][0] for q in qs]; bs=sorted(sum(d[rng.randrange(len(d))] for _ in d)/len(d) for _ in range(5000))
    P(f"   8B 상위 2 − ParSeR(qwen_8b): {sum(d)/len(d):+.3f} [{bs[125]:+.3f}, {bs[4874]:+.3f}]")
open("out/parser_출력.txt","w",encoding="utf-8").write("\n".join(out)+"\n")
