"""v7 결과가 온전한지 검사한다(정답 없이). 사용: python3 verify_k7.py <result_k7.json이 든 폴더>
PASS가 나와야 끝난 것이다. 점수가 좋은지 나쁜지는 보지 않는다(그것은 채점에서 본다)."""
import sys, os, json, math
p = os.path.join(sys.argv[1], "result_k7.json"); bad, warn = [], []
if not os.path.isfile(p):
    print("실패: result_k7.json 없음"); print("FAIL (1개)"); sys.exit(1)
K = json.load(open(p, encoding="utf-8")); st = K.get("status", {}); tr = K.get("train", {})
for s in ("T1_build_train", "T2_mine", "T3_train", "T4_rr_top100"):
    if not st.get(s, "").startswith("ok"): bad.append(f"단계 {s}: {st.get(s, '없음')}")
if not st.get("T5_rr_rest", "").startswith("ok"): warn.append(f"나머지 후보 다시 채점(T5)이 덜 됐다: {st.get('T5_rr_rest', '없음')} → 상위 100까지만으로 판정한다")
if K.get("meta", {}).get("fake"): bad.append("가짜 모드 결과다")
for s in ("T6_khum_embed", "T7_khum_rr"):
    v = st.get(s, "")
    if v and not v.startswith("ok") and "파일 없음" not in v: bad.append(f"사람 질문 단계 {s}: {v}")
if tr.get("too_few"): bad.append("훈련이 너무 적게 됐다(too_few)")
if tr.get("skipped_steps"): warn.append(f"숫자가 아닌 손실로 건너뛴 걸음 {tr.get('skipped_steps')}번")
c = tr.get("counts", {})
if c and c.get("long_single", 0) + c.get("long_pair", 0) == 0: warn.append("Kaggle 교재(긴 글)가 없이 짧은 질문만으로 가르쳤다")
if tr.get("queries_seen", 0) < 1200: bad.append(f"훈련에서 본 글이 {tr.get('queries_seen')}개뿐이다")
elif tr.get("queries_seen", 0) < 2500: warn.append(f"훈련에서 본 글이 {tr.get('queries_seen')}개다(예상 3,000개쯤)")
ls = tr.get("loss_by_250_steps") or []
if not ls or any((not isinstance(x, (int, float))) or math.isnan(x) or math.isinf(x) for x in ls): bad.append(f"훈련 손실 기록이 없거나 숫자가 아니다: {ls}")
vb, va = tr.get("val_top1_before"), tr.get("val_top1_after")
if vb is None or va is None: bad.append("훈련 전후 확인 숫자가 없다")
elif va <= vb: warn.append(f"확인용 글에서 정답 1등 비율이 안 올랐다({vb} → {va}). 배우지 못했을 수 있다")
T = K.get("rr8T", {}).get("klay", {})
few = sum(1 for q in T if len(T[q]) < 100)
if len(T) != 226: bad.append(f"가르친 점수가 있는 문항이 {len(T)}/226")
if few: bad.append(f"가르친 점수가 100개보다 적은 문항 {few}개")
vals = [v for q in T for v in T[q].values()]
if vals:
    if any((not isinstance(v, (int, float))) or math.isnan(v) or not (0 <= v <= 1) for v in vals): bad.append("가르친 점수에 숫자가 아니거나 0~1을 벗어난 값이 있다")
    m = sum(vals) / len(vals)
    if max(vals) - min(vals) < 0.05: bad.append(f"가르친 점수가 거의 다 같다(평균 {m:.3f}). 모델이 망가졌을 수 있다")
    if m > 0.9 or m < 0.001: warn.append(f"가르친 점수 평균이 {m:.3f}로 한쪽에 몰렸다")
if st.get("T7_khum_rr", "").startswith("ok"):
    hs, ht, ha = K.get("src", {}).get("khum", {}), K.get("rr8T", {}).get("khum", {}), K.get("rr8", {}).get("khum", {})
    m = sum(1 for h in hs if len(ht.get(h, {})) < 100 or len(ha.get(h, {})) < 100)
    if m: bad.append(f"사람 질문 중 점수가 빠진 것 {m}/{len(hs)}")
    print("사람 질문:", len(hs), "개")
print(f"v7: 교재 {c} | 본 글 {tr.get('queries_seen')}개, {tr.get('train_seconds')}초 | 손실 {ls} | 확인 {vb} → {va} | 걸린 초 {K.get('meta', {}).get('seconds_total')}")
for w in warn: print("주의:", w)
for b in bad: print("실패:", b)
print("PASS" if not bad else f"FAIL ({len(bad)}개)"); sys.exit(0 if not bad else 1)
