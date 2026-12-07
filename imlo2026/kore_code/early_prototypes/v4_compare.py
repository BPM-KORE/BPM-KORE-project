# Extracted verbatim from the single code cell of notebooks/v4_compare.ipynb (Colab/Kaggle notebook).
# ============================================================================
# KORE v4 겨루기 셀 (2026-11-17) — Colab 단일 셀. T4 런타임에서 "모두 실행".
#
# 무엇을 하나: 새 시험 문항(AI 작성, 일반인 질문 + 전문가 질문 짝)에서 여러 RAG 방식과 KORE v4를 한 번에 겨룬다.
#   상대: 기본 RAG, dense, 하이브리드+재순위(표준 스택), HyDE, RAG-Fusion, Qwen3 임베딩+Qwen3 재순위(센 모델 스택),
#         세 검색기 합치기+Qwen3 재순위
#   KORE v4: 근거 재작성 + 검색기 여러 개 합치기 → [후보 순위, LLM 채점, bge 재순위, Qwen3 재순위]를 RRF로 합쳐 상위 3
# 이 셀은 채점하지 않는다. 순위와 점수만 남긴다. 유료 API 없음, 비밀키 없음.
# Drive를 연결하면(처음에 뜨는 창에서 허용) 중간 결과를 저장하고, 끊겨도 같은 셀을 다시 실행하면 이어서 돈다.
# 예상 시간: T4에서 1시간 45분 안팎(모델 4개를 새로 받는다).
# ============================================================================
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback

T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


FAKE = os.environ.get("KORE_FAKE") == "1"
REPO_URL = "https://github.com/BPM-KORE/BPM-KORE-project.git"
REPO = os.environ.get("KORE_REPO_DIR", "/content/BPM-KORE-project")
COMMIT = "50d349e"
RUN_NAME = "KORE_results/2026-11-17_v4_tournament"
DENSE_MODEL = "BAAI/bge-m3"
CE_MODEL = "BAAI/bge-reranker-v2-m3"
QEMB_MODEL = "Qwen/Qwen3-Embedding-4B"
QRR_MODEL = "Qwen/Qwen3-Reranker-4B"
QTASK = "Given a web search query, retrieve relevant passages that answer the query"
DEPTH, POOL, RRF_K = 30, 20, 60
NEW_CAP, REWRITE_CAP, SHORT_CAP = 256, 160, 120
GROUND_DOCS, GROUND_CHARS, RERANK_CHARS = 8, 220, 1500

AUTH_LAY = [
    ("A01", "개인정보 유출 피해가 미미하다면 과징금으로 끝날 수 있을까?"),
    ("A02", "자신의 개인정보가 유출되었다는 알림은 어떤 과정을 거쳐서 진행될까?"),
    ("A03", "닉네임도 개인정보일까?"),
    ("A04", "CCTV에 저장된 걸 개인정보로 볼 수 있을까?"),
    ("A05", "공익적 성격을 띄는 정보인데 공개되면 개인에게 피해가 가는 정보는 공개되지 않을 수 있을까?"),
    ("A06", "통신 설비를 시공하거나 다루는 기술자가 되기 위한 자격 요건은?"),
    ("A07", "통신 설비 설치 중에 통신을 이용하는 다른 서비스에 지장이 생기면 손해배상 절차는?"),
    ("A08", "공공기관 서비스에서 개인정보 유출이 일어날 경우에 대한 대처방안으로 법률로 정한게 있나요"),
    ("A09", "전자정부에서 시스템문제에 대응하는 정해진 절차에는 무엇이있나요"),
    ("A10", "공공기관간 국민의 개인정보를 공유하는 경유가있나요?"),
    ("A11", "공공기관의 데이터의 저작권은 어떻게 되나요"),
    ("A12", "공공데이터를 요청할때 정해진 문서양식이 있나요"),
    ("A13", "공기업임원의 인사에 관해서 정해진 규정들이 있을까요"),
    ("A14", "공기업의 채용지리 발생시에 대한 대응방안이 정해져있나요"),
]
TEST = json.loads(r'''[{"qid": "T001", "lay": "설문 자료에서 이름이랑 연락처 가리면 응답자한테 다시 허락 안받아도 되나요? 다른 연구팀에 넘길때는요?", "exp": "개인정보 보호법 제28조의2에 따라 개인정보처리자는 정보주체의 동의 없이 어떤 목적으로 가명정보를 처리할 수 있고, 제3자에게 제공할 때 주의할 점은 무엇인가?"}, {"qid": "T002", "lay": "내 병원 기록을 다른 앱으로 옮겨 달라고 할 때 뭘 정해서 말해야 해? 취소는 더 어렵게 해도 되는 거야?", "exp": "개인정보 보호법 시행령 제42조의5에 따라 정보주체가 제3자전송요구를 할 때 특정해야 하는 사항과 철회 방법의 기준은 무엇입니까?"}, {"qid": "T003", "lay": "내 정보 다른 업체로 옮겨달라는 요청 거절 이유 통보", "exp": "개인정보 보호법 시행령 제42조의8에 따라 정보전송자가 정보주체의 전송 요구를 거절하거나 전송을 중단할 수 있는 경우는 언제이며, 거절 시 어떻게 통지해야 하나요?"}, {"qid": "T004", "lay": "시청에서 일한 지 이제 1년 좀 넘었어요. 업무 시스템 들어갈 때마다 본인 확인을 하는데 그게 어떤 방식인지 궁금하더라고요. 중요한 정보 다루면 로그인을 더 까다롭게 할 수도 있는지, 그리고 직원마다 볼 수 있는 범위가 왜 다른지 알고 싶어요.", "exp": "전자정부법 시행령 제37조에 따라 업무담당자의 신원 확인 방법과 접근범위는 어떻게 정해집니까?"}, {"qid": "T005", "lay": "개인정보 유출 조정 회의, 신청한 내가 들어가서 지켜봐도 돼? 회의 날짜는 위원들한테 언제 알려줘?", "exp": "개인정보 보호법 시행령 제51조에 따르면 분쟁조정위원회 회의는 공개되며, 당사자가 방청할 수 있습니까?"}, {"qid": "T006", "lay": "얼마 전에 이사하면서 이것저것 정리하다가 어떤 사이트에 내 주소랑 전화번호가 옛날 걸로 잘못 들어가 있는 걸 봤어요. 그래서 고쳐 달라고, 아니면 아예 지워 달라고 했는데 아직 답이 없네요. 업체는 며칠 안에 어떻게 알려줘야 하고, 그 업체가 다른 데서 받아 온 정보면 또 다른가요?", "exp": "개인정보 보호법 시행령 제43조에 따라 정보주체가 개인정보의 정정·삭제를 요구하면 개인정보처리자는 어떻게 처리하고 결과를 통지해야 하나요?"}, {"qid": "T007", "lay": "저희 회사가 작년에 고객 정보 문제로 벌금 같은 돈을 냈거든요. 사장님이 억울하다고 소송까지 했는데 법원이 그 처분이 잘못됐다고 했어요. 낸 돈 돌려받을 때 이자도 붙는지, 그리고 이유만 고쳐서 다시 벌을 매기면 이미 낸 돈은 어떻게 되는지 궁금해요.", "exp": "개인정보 보호법 제64조의2에 따라 법원 판결로 과징금을 환급할 때 환급가산금은 어떻게 계산되며, 새 과징금이 부과되면 어떻게 정산됩니까?"}, {"qid": "T008", "lay": "우리 애가 이제 열두 살인데 요즘 친구들이 다 하는 게임이 있다고 매일 졸라요. 사이트에 가입하려니까 이름이랑 생년월일을 넣으라고 하더라고요. 애 혼자 가입해도 되는 건지, 부모가 뭘 해줘야 하는지, 사이트도 애한테 설명할 때 지켜야 하는 게 있나요?", "exp": "개인정보 보호법 제22조의2에 따라 만 14세 미만 아동의 개인정보를 처리하려면 누구의 동의가 필요하며 어떤 의무가 따르는가?"}, {"qid": "T009", "lay": "구청에서 알려준 정부 혜택, 신청은 구청에 내면 되나요?", "exp": "전자정부법 제12조의4에 따라 지방자치단체의 장은 공공서비스 목록을 제공받은 사람의 서비스 신청서를 어떻게 처리해야 합니까?"}, {"qid": "T010", "lay": "회원 개인정보 이용내역 알림 주기", "exp": "개인정보 보호법 시행령 제15조의3에 따라 개인정보 이용ㆍ제공 내역을 통지해야 하는 개인정보처리자의 기준과 통지 방법은 무엇입니까?"}, {"qid": "T011", "lay": "분쟁 해결 기관에서 온 해결안 답장 안 하면 어떻게 돼?", "exp": "개인정보 보호법 제47조에 따라 분쟁조정위원회가 제시한 조정안을 당사자가 수락하지 않고 가만히 있으면 어떻게 됩니까?"}, {"qid": "T012", "lay": "같은 업체 정보 유출로 동네 사람들이 단체로 조정을 한다더라고. 나도 피해자인데 그때는 몰라서 그냥 넘어갔거든. 지금이라도 끼려면 어디서 공지를 보고, 며칠 안에 신청해야 해?", "exp": "개인정보 보호법 시행령 제53조에 따른 집단분쟁조정 절차 개시 공고의 방법과 다른 정보주체가 참가할 수 있는 최소 공고 기간은 어떻게 됩니까?"}, {"qid": "T013", "lay": "작은 쇼핑몰인데 개인정보 잘 관리한다는 인증 받으려면 어떻게 신청하나요?", "exp": "개인정보 보호법 시행령 제34조의2에 따라 개인정보 보호 인증을 받으려면 인증기관에 어떤 사항이 담긴 신청서를 내야 하고 심사는 어떻게 진행되는가?"}, {"qid": "T014", "lay": "직원 다섯 명 정도 있는 작은 회사를 하고 있어요. 얼마 전 거래처 사장님한테 고객 정보 책임자를 정해야 한다는 말을 들었는데요. 아무 직원한테나 맡겨도 되나요, 아니면 제가 직접 해야 하나요?", "exp": "개인정보 보호법 시행령 제32조에 따라 공공기관 외의 개인정보처리자는 누구를 개인정보 보호책임자로 지정해야 합니까?"}, {"qid": "T015", "lay": "가게 CCTV 녹음 몰래 보기 처벌", "exp": "개인정보 보호법 제72조에 따라 3년 이하의 징역 또는 3천만원 이하의 벌금에 처해지는 행위는 무엇인가?"}, {"qid": "T016", "lay": "단체로 유출 피해 조정 신청했는데 한명이 따로 소송걸면 나머지 절차도 멈추나여?", "exp": "개인정보 보호법 시행령 제55조에 따라 집단분쟁조정 절차가 개시된 뒤 일부 당사자가 요건을 갖추지 못하게 되면 절차는 어떻게 되는가?"}, {"qid": "T017", "lay": "허락 없이 광고 연락이 계속 오는데 나라 어디에 신고하면 되고 거기서 뭘 해줘?", "exp": "개인정보 보호법 제62조에 따라 개인정보 침해를 당한 사람은 어디에 어떻게 침해 사실을 신고할 수 있습니까?"}, {"qid": "T018", "lay": "정보시스템 점검 업체 등록 취소 영업정지 사유", "exp": "전자정부법 제62조에 따라 행정안전부장관이 감리법인의 등록을 반드시 취소해야 하는 경우는 언제입니까?"}, {"qid": "T019", "lay": "동네에서 직원 둘이랑 작은 가게를 하고 있어요. 단골이 많아서 손님 연락처랑 예약 정보를 꽤 모아 뒀거든요. 개인정보 담당자를 꼭 따로 정해야 하나요, 안 정하면 그건 누가 맡는 거예요?", "exp": "개인정보 보호법 제31조에 따라 개인정보처리자는 개인정보 보호책임자를 반드시 지정해야 하며, 종업원 수 등이 일정 기준에 못 미치면 지정하지 않을 경우 누가 책임자가 됩니까?"}, {"qid": "T020", "lay": "요즘 해외 직구를 자주 해서 이런저런 사이트에 가입을 많이 했거든. 근데 그중 한 회사가 내 정보를 외국 업체로 계속 넘기고 있다는 기사를 봤어. 나라에서 이걸 멈추라고 할 수 있다던데, 어떤 경우에 그렇게 하는 거야?", "exp": "개인정보 보호법 시행령 제29조의11에 따라 보호위원회가 개인정보의 국외 이전 중지를 명할 때 종합적으로 고려하는 사항은 무엇입니까?"}, {"qid": "T021", "lay": "가게 매각 고객 연락처 새 주인 넘어감 사전 통지", "exp": "개인정보 보호법 제27조에 따라 영업양도로 개인정보를 이전할 때 개인정보처리자는 정보주체에게 무엇을 미리 알려야 합니까?"}, {"qid": "T022", "lay": "회사가 내 정보를 해외 서버에 맡겨도 되나요? 동의받을 때 뭘 알려줘야 해?", "exp": "개인정보 보호법 제28조의8에 따라 개인정보처리자가 개인정보를 국외로 이전할 수 있는 경우와 동의를 받을 때 미리 알려야 할 사항은 무엇입니까?"}, {"qid": "T023", "lay": "구청에 서류를 내야 하는데 안내문에는 종이로만 내라고 적혀 있더라고요. 평일엔 학원 때문에 시간이 안 나서 직접 가기가 힘들어요. 인터넷으로 내도 직접 낸 거랑 똑같이 쳐주는지, 첨부 서류는 스캔해서 올려도 되는지 궁금해요.", "exp": "전자정부법 제7조에 따라 법령이 종이문서 신청을 정하고 있어도 행정기관은 전자문서로 신청과 통지를 하게 할 수 있으며, 그 경우 법적 효력은 어떻게 됩니까?"}, {"qid": "T024", "lay": "내정보 열람 비용 회사 잘못", "exp": "개인정보 보호법 시행령 제47조에 따를 때, 개인정보처리자는 열람등요구의 사유가 자신에게 있는 경우에도 수수료와 우송료를 청구할 수 있습니까?"}, {"qid": "T025", "lay": "개인정보 위험 점검 업체 지정 요건 인력 실적", "exp": "개인정보 보호법 시행령 제36조에 따라 개인정보 영향평가기관으로 지정받으려면 법인이 어떤 요건을 갖춰야 하며 어떤 경우에 지정이 취소됩니까?"}, {"qid": "T026", "lay": "손님이 개인정보 피해로 조정 신청했는데 나 참여 안하려면 언제까지 말 해야돼?", "exp": "개인정보 보호법 시행령 제51조의2에 따라 개인정보처리자가 분쟁조정에 응하지 않으려면 언제까지 어떤 내용을 분쟁조정위원회에 알려야 합니까?"}, {"qid": "T027", "lay": "구청 cctv 관리 업체에 맡길때 계약서에 뭐 넣어야돼? 안내판에 업체이름도 써야 하나", "exp": "개인정보 보호법 시행령 제26조에 따라 공공기관이 고정형 영상정보처리기기 운영 사무를 위탁할 때 위탁 문서에 포함할 사항과 안내판 표시 의무는 무엇입니까?"}, {"qid": "T028", "lay": "관공서 서류 안내도 기관끼리 내 정보 알아서 가져오는거 어디서 관리하는 거야?", "exp": "전자정부법 시행령 제42조에 따라 행정정보 공동이용센터가 수행하는 업무에는 어떤 것이 있습니까?"}, {"qid": "T029", "lay": "시청 개인정보 보유 목록 공개 확인 방법", "exp": "개인정보 보호법 제32조에 따라 공공기관이 개인정보파일을 운용할 때 보호위원회에 등록해야 하는 사항과 등록 면제 대상은 무엇입니까?"}, {"qid": "T030", "lay": "광고 문자 동의 안 하면 쇼핑몰 가입 못 하게 막아도 되나요?", "exp": "개인정보 보호법 제22조에 따라 개인정보처리자가 정보주체의 동의를 받을 때 동의 사항을 구분해 각각 받아야 하는 경우와, 선택 동의를 하지 않았다는 이유로 서비스 제공을 거부할 수 없는 범위는 어떻게 됩니까?"}, {"qid": "T031", "lay": "관공서에 스캔해서 올린 서류, 진짜 권한 있는 사람이 만든 건지 어떻게 확인하나요?", "exp": "전자정부법 시행령 제23조에 따라 구비서류를 전자문서로 접수한 경우 작성자가 작성권한이 있는지 어떻게 확인합니까?"}, {"qid": "T032", "lay": "관공서가 자료 안 줘서 중재 신청했는데 거절될 수도 있어? 그사이 상대가 소송 걸면 어떻게 돼?", "exp": "공공데이터법 제33조에 따라 분쟁조정위원회는 어떤 경우에 조정을 거부할 수 있고, 조정 진행 중 한쪽이 소를 제기하면 어떻게 됩니까?"}, {"qid": "T033", "lay": "한국에 사무실 없는 해외 앱 회사도 한국에 연락 담당자를 꼭 둬야 하나요?", "exp": "개인정보 보호법 제31조의2에 따라 국내에 주소나 영업소가 없는 개인정보처리자는 국내대리인을 지정해야 하는가, 그리고 국내대리인은 어떤 업무를 대리하는가?"}, {"qid": "T034", "lay": "구청에서 전산시스템 새로 만드는데 외부업체가 따로 점검해야하나요? 협조는 어떻게 해야돼?", "exp": "전자정부법 제57조에 따라 행정기관등의 장은 어떤 정보시스템에 대해 감리법인에 의한 감리를 받게 해야 합니까?"}, {"qid": "T035", "lay": "정보 유출된 회사가 분쟁조정에 아예 안 나오면 피해자 단체가 대신 소송할 수 있을까?", "exp": "개인정보 보호법 제55조에 따라 법원이 단체소송을 허가하기 위한 요건은 무엇이며, 허가 여부 결정에 불복할 수 있습니까?"}, {"qid": "T036", "lay": "회사가 내 개인정보 맘대로 써서 피해봤는데 소송말고 중간에서 해결해주는 곳에 신청할수 잇어?", "exp": "개인정보 보호법 제43조에 따라 개인정보 분쟁조정을 신청하면 상대방인 개인정보처리자는 반드시 조정에 응해야 합니까?"}, {"qid": "T037", "lay": "관공서 내 정보 열람 본인 확인 지문", "exp": "전자정부법 제43조의2제7항에 따라 정보주체가 본인정보의 제공을 요구할 때 본인임을 증명할 수 있는 방법에는 무엇이 있습니까?"}, {"qid": "T038", "lay": "남의 개인정보 팔아서 번 돈은 뺏기는 거야? 이미 다 썼으면 어떻게 돼?", "exp": "개인정보 보호법 제74조의2에 따르면 제70조부터 제73조까지의 죄로 얻은 이익은 어떻게 처분될 수 있는가?"}, {"qid": "T039", "lay": "조정 기관이 업체 사무실에 직접 와서 조사할 수도 있어? 업체가 서류 안 내면?", "exp": "개인정보 보호법 제45조에 따라 분쟁조정위원회는 조정 신청을 받으면 분쟁당사자에게 자료를 요청하거나 사실조사를 할 수 있는가?"}, {"qid": "T040", "lay": "고지서 이메일 앱 수신 동의", "exp": "전자정부법 시행령 제13조에 따라 중앙행정기관등의 장이 고지서를 전자문서로 통지하려면 사전에 수신자로부터 어떤 확인을 받아야 합니까?"}, {"qid": "T041", "lay": "마감날 저녁에 서류 올렸는데 기관 전산이 고장나서 접수가 안됐어요 제때 낸걸로 인정되나요 마감 언제까지 미뤄지나여", "exp": "전자정부법 제28조에 따르면 행정기관등에 송신한 전자문서는 어느 시점에 발송한 것으로 보고, 수신 측 시스템 장애로 기한 내에 도달하지 못하면 어떻게 됩니까?"}, {"qid": "T042", "lay": "분쟁 심사위원이 상대 회사 대표 친척이면 바꿔 달라고 할 수 있어?", "exp": "개인정보 보호법 제42조에 따라 분쟁조정위원회 위원이 사건에서 제척되는 사유와 당사자의 기피신청 절차는 어떻게 됩니까?"}, {"qid": "T043", "lay": "파산한 적 있으면 통신공사 회사 못 차리나요?", "exp": "정보통신공사업법 제16조에 따라 공사업 등록을 할 수 없는 결격사유에는 어떤 것이 있는가?"}, {"qid": "T044", "lay": "개인정보 유출 집단 조정 최소 인원", "exp": "개인정보 보호법 시행령 제52조에 따라 집단분쟁조정을 신청할 수 있는 사건의 요건과 인원수 산정에서 제외되는 정보주체는 누구입니까?"}, {"qid": "T045", "lay": "부모님 개인정보 내가 대신 업체에 보여달라고 할수있나? 서류는 머 내야돼?", "exp": "개인정보 보호법 시행령 제45조에 따라 정보주체를 대리할 수 있는 자의 범위와 대리 시 제출해야 하는 서류는 무엇입니까?"}, {"qid": "T046", "lay": "조그만 온라인 쇼핑몰을 한 지 2년쯤 됐는데, 아무 사고도 없었는데 정부 기관에서 고객 정보 관리를 살펴보고 고치라는 권고를 보냈어요. 처음엔 스팸인 줄 알았어요. 받아들일지 말지 언제까지 알려줘야 하고, 받아들이면 나중에 어떻게 되는 건가요?", "exp": "개인정보 보호법 제63조의2에 따라 사전 실태점검 후 시정권고를 받은 개인정보처리자는 며칠 이내에 수락 여부를 보호위원회에 통지해야 하며, 수락하면 어떤 효과가 있습니까?"}, {"qid": "T047", "lay": "가게 홈페이지에 개인정보 안내문 안 올리면 벌금 나와? 깎아주는 경우도 있어?", "exp": "개인정보 보호법 제75조제4항에 따라 개인정보 처리방침을 정하지 않거나 공개하지 않은 자에게 과태료를 부과할 수 있습니까?"}, {"qid": "T048", "lay": "작은 군 전산 시설 이웃 지자체 공동 운영", "exp": "전자정부법 제55조에 따라 지방자치단체는 지역정보통합센터를 설립·운영할 수 있습니까?"}, {"qid": "T049", "lay": "정보유출 단체소송은 어느 법원에 내야돼? 회사가 외국회사면 어떻게되나", "exp": "개인정보 보호법 제52조에 따르면 단체소송은 어느 법원의 관할에 전속하는가?"}, {"qid": "T050", "lay": "정부 혜택 안내받으려고 입력한 내 연락처 끝나고도 계속 남아있나요?", "exp": "전자정부법 시행령 제14조의3에 따라 행정안전부장관은 공공서비스 목록이 제공된 후 제공받은 대상자의 개인정보를 어떻게 처리해야 하는가?"}, {"qid": "T051", "lay": "주민센터 공문은 꼭 전자문서로만 해야 하나요? 종이로 해도 되는 경우는?", "exp": "전자정부법 제25조에 따라 행정기관등의 문서는 전자문서를 기본으로 작성해야 하며 예외는 어떤 경우인가요?"}, {"qid": "T052", "lay": "온라인 쇼핑몰에 손님 정보 받을 때 안내문에 뭐 써야 돼?", "exp": "개인정보 보호법 제30조제1항에 따라 개인정보처리자가 개인정보 처리방침에 반드시 포함해야 하는 사항은 무엇입니까?"}, {"qid": "T053", "lay": "내 정보 옮겨 달라고 한 거 제대로 했는지 감독하는 곳이 있을까?", "exp": "개인정보 보호법 시행령 제42조의15에 따라 보호위원회는 정보전송자 등에게 어떤 자료의 제출을 요구할 수 있습니까?"}, {"qid": "T054", "lay": "민원 처리할때 우리 부서 편한거랑 시민 편한거 중 뭐가 우선이에요? 컴퓨터 잘 다루는것도 의무인가요", "exp": "전자정부법 제3조제2항에 따라 공무원은 담당업무를 전자적으로 처리할 때 어떤 점을 우선 고려해야 합니까?"}, {"qid": "T055", "lay": "정부 혜택 찾아주는 서비스, 내가 허락 안 해도 소득이나 가족 정보 가져가나요?", "exp": "전자정부법 제12조의3제2항에 따라 행정안전부장관은 공공서비스 제공 대상자의 동의를 받아 다른 기관이 가진 어떤 자료를 요청할 수 있습니까?"}, {"qid": "T056", "lay": "어떤 회사가 개인정보를 엄청 많이 털려서 저도 피해자 중 한 명이에요. 피해자 카페에서 단체를 끼고 같이 소송을 하자는 얘기가 나왔는데 다들 처음이라 막막해하고 있어요. 법원에 처음 낼 때 뭘 써야 하고 어떤 증거를 붙여야 하나요?", "exp": "개인정보 보호법 제54조에 따라 단체소송을 제기하려는 단체는 법원에 어떤 서류를 내야 하는가?"}, {"qid": "T057", "lay": "지방공사 개인정보 공공기관 해당 여부", "exp": "개인정보 보호법 시행령 제2조에 따라 같은 법 제2조제6호나목의 공공기관에 해당하는 기관에는 어떤 것들이 포함됩니까?"}, {"qid": "T058", "lay": "공공기관에서 일한 지 1년 좀 넘었는데, 우리가 정보를 잘못 다뤘다고 위에서 고치라는 공문이 내려왔어. 처음 겪는 일이라 다들 우왕좌왕하고 있어. 그런 공문엔 원래 뭐가 적혀 있어야 하고, 우리는 어떻게 답해야 하며, 도저히 못 따르겠으면 어떻게 해야 해?", "exp": "개인정보 보호법 시행령 제58조에 따른 개선권고·징계권고를 받은 자는 어떤 조치를 하고 어떻게 통보해야 합니까?"}, {"qid": "T059", "lay": "작년부터 혼자 온라인으로 수제 액세서리 쇼핑몰을 하고 있는데 요즘 주문이 조금씩 늘고 있어. 그런데 같이 장사하는 친구가 손님 정보 새면 물어줄 돈 때문에 보험 들어야 한다고 하더라. 우리 같은 작은 가게도 꼭 들어야 해? 매출이나 손님이 얼마쯤 되면 해당되는 거야?", "exp": "개인정보 보호법 시행령 제48조의7에 따라 손해배상책임 이행을 위한 보험·공제 가입 또는 준비금 적립 의무가 있는 개인정보처리자의 기준은 무엇입니까?"}, {"qid": "T060", "lay": "정부 민원 사이트에서 내가 검색한 거나 들어간 페이지를 정부가 모아서 볼 수 있나요?", "exp": "전자정부법 시행령 제16조제5항에 따라 행정안전부장관은 전자정부 포털 이용자의 방문기록과 검색어를 분석할 수 있습니까?"}, {"qid": "T061", "lay": "피해자 대신 단체가 회사 상대로 소송 걸려면 회원 몇 명 있어야 해?", "exp": "개인정보 보호법 제51조에 따라 단체소송을 제기할 수 있는 소비자단체와 비영리민간단체의 요건은 무엇인가?"}, {"qid": "T062", "lay": "컴퓨터로 만든 문서도 종이 문서랑 효력이 똑같나요?", "exp": "전자정부법 제26조에 따르면 행정기관등이 작성한 전자문서는 언제 성립하며, 종이문서와 같은 효력을 가지는가?"}, {"qid": "T063", "lay": "불났을 때 드론이나 바디캠으로 사람들 찍어도 되나요?", "exp": "개인정보 보호법 시행령 제27조에 따라 이동형 영상정보처리기기로 사람을 촬영할 수 있는 예외 상황은 무엇인가?"}, {"qid": "T064", "lay": "내가 받을 수 있는 지원금 목록 시청에 신청하면 얼마나 걸릴까?", "exp": "전자정부법 시행령 제14조의5에 따라 공공서비스 목록의 열람을 신청하면 지방자치단체의 장은 언제까지 목록을 제공해야 합니까?"}, {"qid": "T065", "lay": "쇼핑몰에 내 정보 뭐 저장돼 있는지 보여달라고 하면 며칠 안에 답해줘야 돼?", "exp": "개인정보 보호법 시행령 제41조에 따라 정보주체가 열람을 요구하면 개인정보처리자는 며칠 이내에 열람 가능 여부를 통지해야 합니까?"}, {"qid": "T066", "lay": "쇼핑몰 개인정보 안내문 대충 써놓으면 나라에서 고치라고 할수도 있어? 뭘보는거야", "exp": "개인정보 보호법 제30조의2에 따라 보호위원회는 개인정보 처리방침의 어떤 사항을 평가하고 개선을 권고할 수 있나요?"}, {"qid": "T067", "lay": "대출 심사를 프로그램이 자동으로 해서 거절됬는데 이유 설명해달라고 하거나 거부할수있나요?", "exp": "개인정보 보호법 제37조의2에 따라 정보주체는 인공지능 등 완전 자동화된 결정을 거부하거나 설명을 요구할 수 있는가?"}, {"qid": "T068", "lay": "저는 학생 수가 2만 명 넘는 대학교에서 전산 쪽 일을 하고 있어요. 이번에 인사이동 때문에 개인정보 책임자가 바뀌게 됐는데, 저도 처음 맡는 일이라 정신이 없네요. 책임자 바뀐 걸 나라에 신고해야 하는지, 언제까지 해야 하는지, 그리고 책임자가 눈치 안 보고 일하게 학교가 해줘야 하는 게 있는지 궁금해요.", "exp": "개인정보 보호법 시행령 제32조에 따라 개인정보 보호책임자를 지정·변경·해제하면 며칠 이내에 신고해야 하고 책임자의 독립성 보장을 위해 처리자가 지켜야 할 사항은 무엇입니까?"}, {"qid": "T069", "lay": "요즘 동사무소 갈 때마다 무슨 지원금이 이렇게 많은지 이름도 다 달라서 헷갈려요. 어머니가 바우처 얘기를 하시길래 찾아보다가 궁금해졌는데, 정부 혜택 공식 목록에는 현금 주는 것만 들어가나요, 이용권이나 요금 깎아 주는 것도 들어가나요?", "exp": "전자정부법 시행령 제14조의2에 따라 공공서비스로 지정해야 하는 재화·서비스의 범위는 어디까지인가요?"}, {"qid": "T070", "lay": "소송 중에 낸 우리 가게 영업 자료, 상대가 딴 데 못 쓰게 막는 방법은?", "exp": "개인정보 보호법 제39조의4에 따라 법원이 비밀유지명령을 내리려면 신청인은 무엇을 소명해야 하고 명령은 언제 효력이 생깁니까?"}, {"qid": "T071", "lay": "공공데이터 거부 위원회 위원 임기", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제29조에 따른 공공데이터분쟁조정위원회의 위원 임기와 연임 가능 횟수, 의결 정족수는 어떻게 됩니까?"}, {"qid": "T072", "lay": "다른업체에 우리 회사 이름이랑 허가증 빌려줬는데 영업정지 될수도 잇나요? 아예 허가 취소되는 경우는?", "exp": "정보통신공사업법 제66조에 따라 공사업자의 영업정지나 등록취소를 받게 되는 사유는 무엇이며, 반드시 등록취소를 해야 하는 경우는 어떤 때인가?"}, {"qid": "T073", "lay": "전에 학원 알바할 때 학생들 번호를 좀 알게 됐어요. 지금은 그만둔 지 반년쯤 됐는데, 같이 일하던 사람이 그 번호를 친구 가게 홍보에 넘기려고 하더라고요. 일하면서 알게 된 남의 연락처를 이렇게 써도 되는 건가요?", "exp": "개인정보 보호법 제59조에서 개인정보를 처리하거나 처리했던 자에게 금지하는 행위는 무엇입니까?"}, {"qid": "T074", "lay": "동사무소 서류 또 떼오라고 전산 확인", "exp": "전자정부법 제4조제3항에 따라 행정기관등이 행정정보 공동이용으로 확인할 수 있는 사항을 민원인에게 제출하도록 요구할 수 있습니까?"}, {"qid": "T075", "lay": "개인정보 속여서 빼내 팔면 처벌 관공서 전산 자료 삭제", "exp": "개인정보 보호법 제70조에 따라 10년 이하의 징역 또는 1억원 이하의 벌금에 처해지는 행위는 무엇입니까?"}, {"qid": "T076", "lay": "대출 앱 자동 심사에서 떨어졌는데 설명 요구하면 언제까지 답해줘야 해?", "exp": "개인정보 보호법 시행령 제44조의3에 따라 정보주체가 자동화된 결정을 거부하거나 설명을 요구하면 개인정보처리자는 며칠 안에 어떤 조치를 해야 합니까?"}, {"qid": "T077", "lay": "공무원 아닌 외주 업체 직원이 돈 받고 사고 치면 공무원처럼 처벌받나요?", "exp": "전자정부법 제75조에 따라 공무원이 아닌 사람이 형법상 뇌물 등 규정을 적용받을 때 공무원으로 의제되는 경우는 어떤 사람인가?"}, {"qid": "T078", "lay": "알바 지원서 주민번호 면허번호 특별히 조심할 번호", "exp": "개인정보 보호법 시행령 제19조가 정하는 고유식별정보에는 어떤 정보가 포함되는가?"}, {"qid": "T079", "lay": "요즘 정부 민원 사이트를 자주 쓰는데 로그인도 자꾸 풀리고 메뉴도 찾기 너무 힘들더라고요. 동생도 같은 불만이라 아예 개선 의견을 내볼까 해요. 이런 의견 내면 사이트가 꼭 받아줘야 하고 실제로 반영되기도 하나요?", "exp": "전자정부법 제17조에 따라 행정기관등의 장은 전자정부서비스에서 이용자의 건의와 정책제안을 어떻게 다뤄야 합니까?"}, {"qid": "T080", "lay": "다음 주에 사회 시간에 조별 발표가 있는데 내가 개인정보 파트를 맡았어. 조원 한 명은 자료 조사를 하나도 안 해서 좀 짜증나는 중이고. 나라에서 개인정보 지키는 큰 계획을 몇 년마다 세우는지, 거기에 뭐가 들어가는지 알려줄 수 있어?", "exp": "개인정보 보호법 제9조에 따라 보호위원회는 개인정보 보호 기본계획을 몇 년마다 수립하며 어떤 사항이 포함되어야 합니까?"}, {"qid": "T081", "lay": "내 기록 다른 서비스로 옮겨 달라고 하면 며칠 안에 해줘야 해?", "exp": "개인정보 보호법 시행령 제42조의6에 따라 정보전송자는 전송 요구를 받으면 언제까지, 어떤 방식으로 개인정보를 전송해야 하는가?"}, {"qid": "T082", "lay": "학원 개인정보 동의 전화나 이메일로 받아도 대나요? 동의서에 뭘 눈에띄게 써야해?", "exp": "개인정보 보호법 시행령 제17조에 따라 개인정보처리자가 정보주체의 동의를 받을 수 있는 방법과 서면 동의 시 눈에 띄게 표시해야 하는 중요한 내용은 무엇입니까?"}, {"qid": "T083", "lay": "온라인 민원에 스캔본 올렸는데 원본 종이도 따로 내야 돼?", "exp": "전자정부법 시행령 제5조에 따라 전자문서로 신청할 때 첨부된 전자화문서에 대해 행정기관이 별도로 종이문서를 요구할 수 있습니까?"}, {"qid": "T084", "lay": "통신공사 업체 현장 이탈 폐업 미신고 과태료", "exp": "정보통신공사업법 제78조에 따라 과태료 부과 대상이 되는 위반 행위와 각 과태료 상한액은 어떻게 됩니까?"}, {"qid": "T085", "lay": "구청에서 주민 명단 파일 새로 만들면 어디에 언제까지 알려야 하나요? 바뀌면 또 해야 돼요?", "exp": "개인정보 보호법 시행령 제34조에 따라 개인정보파일을 운용하는 공공기관의 장은 언제까지 보호위원회에 등록을 신청해야 하는가?"}, {"qid": "T086", "lay": "다른 단체가 같은 유출 건으로 단체 소송 냈다가 졌으면 우리가 다시 소송 걸 수 있을까?", "exp": "개인정보 보호법 제56조에 따라 단체소송에서 원고 청구를 기각하는 판결이 확정되면 다른 단체가 같은 사안으로 다시 단체소송을 제기할 수 있는가?"}, {"qid": "T087", "lay": "정부기관이 가진 내정보 보려면 어디에 어떻게 신청해? 신청했다는 증명서도 받을수있나", "exp": "전자정부법 시행령 제50조에 따라 정보주체가 본인에 관한 행정정보의 열람을 신청하는 방법과 접수증 발급 절차는 어떻게 됩니까?"}, {"qid": "T088", "lay": "전자문서 첨부 스캔본 원본 일치 확인 요청", "exp": "전자정부법 시행령 제6조에 따라 전자문서에 첨부된 전자화문서가 행정기관 보관본과 일치하는지 진본성 확인을 요청하면 기관장은 이에 응해야 합니까?"}, {"qid": "T089", "lay": "초등학생 애 앱 정보 부모가 대신 볼 수 있나? 우편으로 받으면 돈 내야 해?", "exp": "개인정보 보호법 제38조에 따라 만 14세 미만 아동의 법정대리인이 개인정보처리자에게 열람등요구를 할 수 있으며, 처리자가 수수료를 청구할 수 있습니까?"}, {"qid": "T090", "lay": "학원이 다른데로 넘어가면 내 개인정보 넘어간다는거 어떻게 알려줘야돼?", "exp": "개인정보 보호법 시행령 제29조에 따라 영업양도 사실을 정보주체에게 알릴 수 없는 경우 어떤 방법으로 통지합니까?"}, {"qid": "T091", "lay": "공공기관 사이트 너무 쓰기 불편한데 쉽게 만들어야 할 의무 있나요?", "exp": "전자정부법 제16조는 전자정부서비스 이용 촉진을 위해 행정기관등의 장에게 어떤 책무를 지우나요?"}, {"qid": "T092", "lay": "어르신이나 장애인 혜택 여기저기 흩어져있는데 기관이 한데 모아서 부처에 알려주는 규칙 있어?", "exp": "전자정부법 제12조의2에 따라 중앙행정기관등의 장은 노인·장애인 등에게 제공하는 재화와 서비스를 어떻게 처리해야 합니까?"}, {"qid": "T093", "lay": "다른 피해자들이 단체로 신청한 분쟁에 나도 나중에 낄 수 있어?", "exp": "개인정보 보호법 시행령 제54조에 따라 집단분쟁조정의 당사자가 아닌 정보주체가 추가로 참가하려면 언제까지 어떤 방식으로 신청해야 하며, 인정 여부는 언제 통지됩니까?"}, {"qid": "T094", "lay": "쇼핑몰을 혼자 꾸린 지 3년쯤 됐는데 고객 정보를 해외 서버에 두고 있었어요. 요즘 매출도 별로라 신경 쓸 게 많은데 갑자기 나라에서 그걸 당장 멈추라고 하네요. 이게 억울해서 따지고 싶은데 언제까지 뭘 내야 하고 답은 얼마나 걸려서 오나요?", "exp": "개인정보 보호법 시행령 제29조의12에 따라 국외 이전 중지 명령에 이의를 제기하려면 며칠 이내에 어떤 서류를 제출해야 하며, 보호위원회는 언제까지 결과를 통지하는가?"}, {"qid": "T095", "lay": "구청에서 정보화 일을 맡고 있는데 요즘 야근이 너무 많아서 정신이 없어요. 이번에 주민 명단 전산 파일을 새로 만드는데, 몇 명 이상이면 외부 점검을 꼭 받아야 하나요? 다른 시스템이랑 합치거나 검색 방식만 바꿀 때도 다시 받아야 하는지 궁금해요.", "exp": "개인정보 보호법 시행령 제35조에 따라 공공기관이 개인정보 영향평가를 받아야 하는 개인정보파일의 기준은 무엇인가요?"}, {"qid": "T096", "lay": "정보 유출 피해자 여러 명이 한꺼번에 조정 신청할 수 있을까?", "exp": "개인정보 보호법 제49조에 따른 집단분쟁조정은 누가 신청할 수 있고, 절차와 기간은 어떻게 되는가?"}, {"qid": "T097", "lay": "내 정보 고쳐 달라고 했는데 계속 쓰고 남한테 넘기는 회사, 처벌받을 수도 있나요?", "exp": "개인정보 보호법 제73조에 따라 정정·삭제나 처리정지 요구를 받고도 조치하지 않고 개인정보를 계속 이용한 자는 어떤 처벌을 받는가?"}, {"qid": "T098", "lay": "이번에 신호위반으로 벌금이 나오고 이것저것 수수료 낼 것도 몇 개 생겼어요. 저는 은행 가서 현금으로만 내는 줄 알고 점심시간에 나가려고 했거든요. 인터넷으로 카드나 간편결제로 내도 되는 건가요?", "exp": "전자정부법 제14조에 따라 행정기관은 다른 법령이 현금 납부를 규정한 세금이나 과태료 등도 전자결제로 납부하게 할 수 있는가?"}, {"qid": "T099", "lay": "이름 가린 고객 자료를 다른 회사 자료랑 합친 결과 가져오려면 누구 승인 받아야 할까?", "exp": "개인정보 보호법 시행령 제29조의3에 따라 결합신청자가 결합전문기관에서 결합한 가명정보를 외부로 반출하려면 어떤 요건과 절차를 거쳐야 하는가?"}, {"qid": "T100", "lay": "탈퇴한 업체 개인정보 이용 중지 요청 처리 기간", "exp": "개인정보 보호법 시행령 제44조에 따라 정보주체가 처리정지를 요구한 경우 개인정보처리자는 며칠 이내에 어떤 방식으로 결과를 통지해야 합니까?"}, {"qid": "T101", "lay": "조정 중인데 기관에서 가게 자료 보러 온대요 미리 연락 주나요? 거부해도돼요?", "exp": "개인정보 보호법 시행령 제51조의3제2항에 따라 분쟁조정위원회는 조사·열람 전에 대상자에게 언제까지 무엇을 알려야 합니까?"}, {"qid": "T102", "lay": "관공서에 온라인으로 낸 서류 접수됐는지 어떻게 알 수 있나요?", "exp": "전자정부법 시행령 제22조에 따라 중앙행정기관등의 장은 전자문서를 접수한 뒤 송신자가 수신 사실을 확인할 수 있도록 어떤 조치를 해야 하는가?"}, {"qid": "T103", "lay": "개인정보 지키는 국가 위원회 위원은 국회의원이나 정당 활동 같이 해도 돼?", "exp": "개인정보 보호법 제7조의6에 따라 보호위원회 위원은 재직 중 어떤 직을 겸하거나 어떤 활동을 할 수 없습니까?"}, {"qid": "T104", "lay": "동사무소 민원창구에 AI상담 넣어도 되나요? 나라 지원도 있을까요?", "exp": "전자정부법 제18조의2에 따라 행정기관등의 장은 인공지능 기술을 활용해 전자정부서비스를 제공할 수 있습니까?"}, {"qid": "T105", "lay": "인터넷 민원 쓸 때 본인 확인은 어떤 방법까지 써도 되나요?", "exp": "전자정부법 제10조에 따라 행정기관등의 장은 전자정부서비스 제공 시 이용자 신원을 어떤 방법으로 확인할 수 있습니까?"}, {"qid": "T106", "lay": "해외 서버 고객정보 이전 중지 명령 이의 기간", "exp": "개인정보 보호법 제28조의9에 따라 보호위원회는 어떤 경우에 개인정보의 국외 이전 중지를 명할 수 있고, 명령을 받은 처리자는 며칠 안에 이의를 제기할 수 있습니까?"}, {"qid": "T107", "lay": "정부 사이트에서 건강검진이나 면허 갱신 날짜 모아서 보여주는 거 내 동의 없이 해도 되는 거야?", "exp": "전자정부법 제9조의2에 따라 행정안전부장관이 제공하는 생활정보 열람서비스는 이용자의 동의 없이도 제공될 수 있습니까?"}, {"qid": "T108", "lay": "어린이 앱 가입할 때 부모가 진짜 동의했는지 어떻게 확인하나요?", "exp": "개인정보 보호법 시행령 제17조의2에 따라 개인정보처리자는 만 14세 미만 아동의 법정대리인 동의 여부를 어떤 방법으로 확인할 수 있는가?"}, {"qid": "T109", "lay": "대학원에서 통계 공부하는 중인데 지도교수님이 이번 학기 안에 결과를 내라고 하셔서 마음이 급해요. 서로 다른 두 기관이 가진 연구 자료를 합쳐서 분석하고 싶은데요. 저희가 직접 합쳐도 되는지, 합친 결과를 밖으로 가져가려면 뭘 해야 하는지 알고 싶어요.", "exp": "개인정보 보호법 제28조의3에 따라 서로 다른 개인정보처리자 간 가명정보를 결합하려면 누가 수행해야 하고, 결합된 정보를 반출하려면 어떤 절차가 필요한가요?"}, {"qid": "T110", "lay": "시청 전산팀에서 일한 지 이제 3년 차인데 이번에 주민 정보가 잔뜩 들어가는 새 시스템을 맡게 됐어요. 팀장님은 휴가 중이라 물어볼 데가 없네요. 이런 시스템 만들 때 정보 새는 위험을 미리 따져보는 걸 꼭 해야 하는지, 그건 누구한테 맡기고 결과는 어디에 내야 하나요?", "exp": "개인정보 보호법 제33조에 따라 공공기관의 장은 어떤 경우에 개인정보 영향평가를 해야 하며, 평가기관 의뢰와 결과 제출 의무는 어떻게 됩니까?"}, {"qid": "T111", "lay": "쇼핑몰에 내 정보 지워달라고 하거나 쓰지 말라고 할 수 있나요?", "exp": "개인정보 보호법 제4조에 따라 정보주체가 가지는 권리에는 어떤 것이 있습니까?"}, {"qid": "T112", "lay": "고객이름 가린 데이터 되돌리는 자료는 어떻게 보관해야돼?", "exp": "개인정보 보호법 시행령 제29조의5에 따라 개인정보처리자가 가명정보에 대해 해야 하는 안전성 확보 조치는 무엇입니까?"}, {"qid": "T113", "lay": "학원 알바생이나 파견직원도 수강생정보 봐도 되나요? 직원교육도 해야돼요?", "exp": "개인정보 보호법 제28조에서 개인정보처리자는 개인정보취급자의 범위와 교육에 관해 어떤 의무를 지는가?"}, {"qid": "T114", "lay": "혼자 작은 온라인 쇼핑몰을 하고 있는데 요즘 매출 분석을 좀 해 보려고 해요. 고객 이름 같은 건 못 알아보게 바꿔서 쓰고 있거든요. 원래대로 되돌리는 자료는 어떻게 보관해야 하고, 따로 기록을 남겨야 하는 게 있나요?", "exp": "개인정보 보호법 제28조의4에 따라 가명정보를 처리하는 개인정보처리자는 추가정보 분리 보관과 처리 기록 작성·보관을 어떻게 해야 합니까?"}, {"qid": "T115", "lay": "심사 위원이 상대 기관 쪽이랑 친척이면 내 사건에서 빼 달라고 할 수 있을까?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제30조에 따라 분쟁조정위원회 위원이 제척되는 사유와 당사자의 기피신청 절차는 어떻게 됩니까?"}, {"qid": "T116", "lay": "회사 다니면서 보안 쪽 일을 몇 년 해 봤는데 이제 독립해서 내 회사를 차려 보려고 해요. 친구 한 명이 같이 하자고는 하는데 아직 확답은 안 했고요. 정보시스템 점검 업체로 나라에 등록하려면 사람은 몇 명, 자본금은 얼마 있어야 하고, 등록 후에 회사 정보가 바뀌면 어떻게 해야 하나요?", "exp": "전자정부법 시행령 제73조에 따라 감리법인으로 등록하려는 법인이 갖추어야 하는 요건은 무엇입니까?"}]''')   # [{"qid","lay","exp"}]  (정답은 이 셀에 없다)

GROUND_PROMPT = (  # 11/16부터 같은 문장
    "아래는 일반인이 쓴 질문과, 그 질문으로 전문 문서 모음을 검색해 나온 문서 발췌 {n}개다. "
    "발췌 중에는 질문과 관계없는 것도 섞여 있다.\n"
    "질문에 답하는 데 관련 있는 발췌에서 쓰는 전문 용어를 골라, 같은 내용을 그 분야 전문가가 물을 법한 "
    "질문 한두 문장으로 다시 써라. 관계없는 발췌의 용어는 쓰지 마라. 다시 쓴 질문만 출력하라.\n\n"
    "질문: {q}\n\n발췌:\n{docs}\n\n전문가 질문:"
)
HYDE_PROMPT = (  # HyDE: 가짜 문서를 지어 그것으로 검색(11/10 S3와 같은 문장)
    "다음은 일반인이 쓴 질문이다. 이 질문의 답이 대한민국 법령 조문에 있다면 그 조문이 어떤 문장으로 "
    "쓰여 있을지, 법령 문체와 법령 용어로 조문 2~3문장을 지어서 써라. 법 이름과 조 번호는 쓰지 말고 "
    "조문 내용만 써라.\n\n질문: {q}\n조문:"
)
MULTI_PROMPT = (  # RAG-Fusion: 같은 질문을 여러 표현으로
    "다음 질문과 같은 내용을 묻는 검색용 질문 3개를 서로 다른 표현으로 써라. "
    "한 줄에 하나씩, 번호나 설명 없이 질문만 써라.\n\n질문: {q}"
)
JUDGE_PROMPT = (  # 11/16부터 같은 문장
    "질문: {q}\n\n문서 제목: {title}\n문서 내용: {text}\n\n"
    "이 문서에 위 질문에 답하는 데 직접 필요한 내용이 들어 있는가? '예' 또는 '아니오'로만 답하라."
)

# ----------------------------- 저장 위치와 이어 하기 -----------------------------
OUT_DIR = os.environ.get("KORE_OUT_DIR", "")
if not OUT_DIR:
    try:
        from google.colab import drive  # type: ignore
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        OUT_DIR = os.path.join("/content/drive/MyDrive", RUN_NAME)
    except Exception as exc:  # Drive를 못 붙이면 런타임 디스크에만 저장한다
        print("Drive 연결 안 됨:", type(exc).__name__, str(exc)[:120])
        OUT_DIR = "/content/kore_v4_out"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "result.json")

RES: dict = {"meta": {}, "status": {}, "rank": {}, "rewrite": {}, "judge": {}, "ce": {}, "qrr": {}}
if os.path.isfile(OUT_JSON):
    try:
        RES = json.load(open(OUT_JSON, encoding="utf-8"))
        print("이전 중간 결과를 읽었다. 이어서 한다:", RES.get("status"))
    except Exception:
        print("이전 파일을 못 읽어 처음부터 한다")
for k in ("meta", "status", "rank", "rewrite", "judge", "ce", "qrr"):
    RES.setdefault(k, {})
RES["meta"].update({"commit": COMMIT, "dense_model": DENSE_MODEL, "ce_model": CE_MODEL, "qemb_model": QEMB_MODEL,
                    "qrr_model": QRR_MODEL, "depth": DEPTH, "pool": POOL, "rrf_k": RRF_K, "fake": FAKE,
                    "out_dir": OUT_DIR})


def save() -> None:
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(RES, fh, ensure_ascii=False)
    os.replace(tmp, OUT_JSON)


def stage(name: str, fn) -> bool:
    t = time.time()
    try:
        fn()
        RES["status"][name] = f"ok {time.time() - t:.0f}s"
        ok = True
    except Exception as exc:
        RES["status"][name] = f"FAIL {type(exc).__name__}: {str(exc)[:300]}"
        RES.setdefault("trace", {})[name] = traceback.format_exc()[-2500:]
        print(traceback.format_exc(), flush=True)
        ok = False
    log(name, RES["status"][name])
    save()
    return ok


# ----------------------------- 준비 -----------------------------
if not os.path.isdir(os.path.join(REPO, ".git")):
    r = subprocess.run(["git", "clone", "-q", REPO_URL, REPO], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("git clone 실패: " + r.stderr[-300:])
r = subprocess.run(["git", "checkout", "-q", COMMIT], cwd=REPO, capture_output=True, text=True)
if r.returncode != 0:
    sys.exit("git checkout 실패: " + r.stderr[-300:])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from kore.generation import GeneratorSpec  # noqa: E402
from kore.io import load_knowledge, load_questions  # noqa: E402
from kore.pipeline import load_config  # noqa: E402
from kore.retrieval import BM25Retriever  # noqa: E402

ITEMS = load_knowledge(os.path.join(REPO, "team/provisional/law/knowledge.csv"))
DEV = [q for q in load_questions(os.path.join(REPO, "experiments/eval_normalization/evaluation_questions_20_v2.csv"), ITEMS)
       if q.split != "test"]
CFG, _ = load_config(os.path.join(REPO, "configs/default.json"))
SPEC = GeneratorSpec.from_json(os.path.join(REPO, "configs/generator.json"))
ID2I = {it.id: i for i, it in enumerate(ITEMS)}
BM25 = BM25Retriever(ITEMS, k1=CFG.bm25_k1, b=CFG.bm25_b, tokenizer_mode=CFG.tokenizer_mode)
SETS = {
    "dev": [(q.question_id, q.question) for q in DEV],
    "lay": AUTH_LAY,
    "tlay": [(x["qid"], x["lay"]) for x in TEST], "texp": [(x["qid"], x["exp"]) for x in TEST],
}
LAY_SETS = ("lay", "tlay")
RES["meta"]["n_items"] = len(ITEMS)
RES["meta"]["n_test"] = len(TEST)

HAS_GPU = False
if not FAKE:
    import torch  # noqa: E402
    HAS_GPU = bool(torch.cuda.is_available())
    RES["meta"]["gpu"] = torch.cuda.get_device_name(0) if HAS_GPU else "none"
    if not HAS_GPU:
        sys.exit("GPU가 없다. 런타임 > 런타임 유형 변경에서 T4 GPU를 고르고 다시 실행한다.")
DEV_ = "cuda" if HAS_GPU else "cpu"
log(f"문서 {len(ITEMS)}개, dev {len(DEV)}, 사람 문항 {len(AUTH_LAY)}, 새 문항 {len(TEST)}, GPU: {RES['meta'].get('gpu', 'fake')}, 저장: {OUT_DIR}")


def free_gpu() -> None:
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()


def load_fp16(cls, name: str, **kw):
    try:
        return cls.from_pretrained(name, dtype=torch.float16, **kw)
    except TypeError:
        return cls.from_pretrained(name, torch_dtype=torch.float16, **kw)


def fake_vec(t: str, dim: int = 64, salt: int = 31) -> list[float]:
    v = [0.0] * dim
    for i in range(len(t) - 1):
        v[(ord(t[i]) * salt + ord(t[i + 1])) % dim] += 1.0
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


class _FakeEncoder:
    name = "fake-encoder"

    def encode(self, texts, kind):
        return [fake_vec(t) for t in texts]


def rank_by(mat: np.ndarray, qv: np.ndarray) -> list[int]:
    s = mat @ qv
    return [int(i) for i in np.lexsort((np.arange(len(s)), -s))[:DEPTH]]


def slot(s: str, qid: str) -> dict:
    return RES["rank"].setdefault(s, {}).setdefault(qid, {})


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    sc: dict[int, float] = {}
    for lst in lists:
        for r, d in enumerate(lst, start=1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r)
    return sorted(sc, key=lambda d: (-sc[d], d))


def pools(s: str, qid: str) -> dict[str, list[int]]:
    """재순위에 넘길 후보 목록들. 없는 신호는 빼고 만든다."""
    r = slot(s, qid)
    g = lambda key: [r[key]] if key in r else []  # noqa: E731
    out = {"dense20": r["q:dense"][:POOL], "hybrid": rrf([r["q:dense"], r["q:bm25"]])[:POOL]}
    if "hyde:dense" in r:
        out["hyde_f"] = rrf([r["q:dense"], r["hyde:dense"]])[:POOL]
    mq = [r[k] for n in (1, 2, 3) for k in (f"mq{n}:dense", f"mq{n}:bm25") if k in r]
    if mq:
        out["ragf"] = rrf([r["q:dense"], r["q:bm25"]] + mq)[:POOL]
    if "rwg:dense" in r:
        out["cand3"] = rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]])[:POOL]
        out["cand4"] = rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]] + g("q:qemb") + g("rwg:qemb"))[:POOL]
    if "q:qemb" in r:
        out["qemb20"] = r["q:qemb"][:POOL]
        out["triple"] = rrf([r["q:dense"], r["q:bm25"], r["q:qemb"]])[:POOL]
    return out


def union(s: str, qid: str, names: tuple[str, ...]) -> list[int]:
    p = pools(s, qid)
    return list(dict.fromkeys(i for n in names if n in p for i in p[n]))


def recall_at(ranked: list[int], gold: list[int], k: int) -> float:
    return sum(1 for g in gold if g in ranked[:k]) / len(gold)


def dev_check(label: str, key: str) -> None:
    R = RES["rank"]["dev"]
    r3 = sum(recall_at(R[q.question_id][key], [ID2I[g] for g in q.expected_source_ids], 3) for q in DEV) / len(DEV)
    r10 = sum(recall_at(R[q.question_id][key], [ID2I[g] for g in q.expected_source_ids], 10) for q in DEV) / len(DEV)
    RES.setdefault("dev_check", {})[label] = [round(r3, 4), round(r10, 4)]
    log(f"  dev {label:<28} R@3 {r3:.3f}  R@10 {r10:.3f}")


# ----------------------------- A: BM25, bge-m3 -----------------------------
ENC = None
D = None


def bge_ranks(s: str, qid: str, variant: str, text: str) -> None:
    r = slot(s, qid)
    if f"{variant}:bm25" not in r:
        r[f"{variant}:bm25"] = [ID2I[c.id] for c in BM25.retrieve(text, k=DEPTH)]
    if f"{variant}:dense" not in r:
        r[f"{variant}:dense"] = rank_by(D, np.asarray(ENC.encode([text], "query")[0], dtype=np.float32))


def stage_a() -> None:
    global ENC, D
    if FAKE:
        ENC = _FakeEncoder()
    else:
        from kore.dense import HFEncoder
        ENC = HFEncoder(DENSE_MODEL)
    D = np.asarray(ENC.encode([f"{i.title}. {i.text}" for i in ITEMS], "passage"), dtype=np.float32)
    D /= np.clip(np.linalg.norm(D, axis=1, keepdims=True), 1e-9, None)
    log("bge-m3 문서 임베딩 완료", D.shape)
    for s, qs in SETS.items():
        for qid, text in qs:
            bge_ranks(s, qid, "q", text)
    dev_check("BM25  [기대 0.483/0.596]", "q:bm25")
    dev_check("dense [기대 0.688/0.917]", "q:dense")


# ----------------------------- 생성 모델(재작성, LLM 채점) -----------------------------
GEN = None
YES_ID = NO_ID = None


def load_gen() -> None:
    global GEN, YES_ID, NO_ID
    if FAKE or GEN is not None:
        return
    from kore.generation import HFGenerator
    GEN = HFGenerator(GeneratorSpec.from_dict({**SPEC.to_dict(), "max_new_tokens": NEW_CAP}))
    tok = GEN._tok
    YES_ID = tok.encode("예", add_special_tokens=False)[0]
    NO_ID = tok.encode("아니오", add_special_tokens=False)[0]
    RES["meta"]["generator"] = GEN.name
    log("생성 모델 로딩 완료")


def unload_gen() -> None:
    global GEN
    if GEN is not None:
        GEN._model = None
        GEN = None
    free_gpu()


def chat_prompt(user_text: str) -> str:
    tok = GEN._tok
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                       add_generation_prompt=True, **(GEN.spec.chat_template_kwargs or {}))
    return user_text


def raw_generate(user_text: str, cap: int) -> str:
    if FAKE:
        q = user_text.split("질문: ")[-1].split("\n")[0]
        return f"{q} 개인정보처리자\n{q} 정보주체\n{q} 통지"
    tok, torch_ = GEN._tok, GEN._torch
    enc = tok(chat_prompt(user_text), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    n_in = int(enc["input_ids"].shape[1])
    with torch_.inference_mode():
        out = GEN._model.generate(**enc, max_new_tokens=cap, do_sample=False, pad_token_id=GEN._pad_id())
    return tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


def parse_multi(text: str, q: str) -> list[str]:
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if len(ln) >= 5][:3]
    return lines + [q] * (3 - len(lines))


def stage_b() -> None:
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            rw = RES["rewrite"].setdefault(s, {}).setdefault(qid, {})
            if not all(k in rw for k in ("ground", "hyde", "multi")):
                load_gen()
            if "ground" not in rw:
                top = slot(s, qid)["q:dense"][:GROUND_DOCS]
                docs = "\n".join(f"[{m}] {ITEMS[i].title}: {ITEMS[i].text[:GROUND_CHARS]}" for m, i in enumerate(top, 1))
                rw["ground"] = raw_generate(GROUND_PROMPT.format(n=len(top), q=q, docs=docs), REWRITE_CAP)
            if "hyde" not in rw:
                rw["hyde"] = raw_generate(HYDE_PROMPT.format(q=q), SHORT_CAP)
            if "multi" not in rw:
                rw["multi"] = raw_generate(MULTI_PROMPT.format(q=q), SHORT_CAP)
            bge_ranks(s, qid, "rwg", rw["ground"] or q)
            bge_ranks(s, qid, "hyde", rw["hyde"] or q)
            for m, mq in enumerate(parse_multi(rw["multi"], q), 1):
                bge_ranks(s, qid, f"mq{m}", mq)
            if n % 10 == 0:
                log(f"재작성 {s} {n}/{len(SETS[s])}")
                save()
    unload_gen()


# ----------------------------- C: Qwen3 임베딩 -----------------------------
def stage_c() -> None:
    global ENC
    ENC = None
    free_gpu()
    need = [(s, qid, v, t) for s in LAY_SETS for qid, q in SETS[s]
            for v, t in (("q", q), ("rwg", RES["rewrite"].get(s, {}).get(qid, {}).get("ground") or q))
            if f"{v}:qemb" not in slot(s, qid)]
    if not need:
        return
    npy = os.path.join(OUT_DIR, "qemb_docs.npy")
    if FAKE:
        embed = lambda texts, is_q: np.asarray([fake_vec(t, salt=17) for t in texts], dtype=np.float32)  # noqa: E731
    else:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QEMB_MODEL, padding_side="left")
        model = load_fp16(AutoModel, QEMB_MODEL).to(DEV_).eval()

        def embed(texts, is_q):
            if is_q:
                texts = [f"Instruct: {QTASK}\nQuery:{t}" for t in texts]
            out = []
            bs = 8 if is_q else 4
            for st in range(0, len(texts), bs):
                batch = tok(texts[st:st + bs], padding=True, truncation=True, max_length=1536, return_tensors="pt").to(DEV_)
                with torch.inference_mode():
                    h = model(**batch).last_hidden_state
                am = batch["attention_mask"]
                if bool(am[:, -1].sum() == am.shape[0]):
                    emb = h[:, -1]
                else:
                    emb = h[torch.arange(h.shape[0], device=h.device), am.sum(dim=1) - 1]
                out.append(torch.nn.functional.normalize(emb.float(), p=2, dim=1).cpu().numpy())
            return np.concatenate(out).astype(np.float32)
    if os.path.isfile(npy):
        QD = np.load(npy)
    else:
        QD = embed([f"{i.title}\n{i.text}" for i in ITEMS], False)
        np.save(npy, QD)
    log("Qwen3 임베딩 문서 완료", QD.shape)
    for st in range(0, len(need), 16):
        part = need[st:st + 16]
        vecs = embed([t for _, _, _, t in part], True)
        for (s, qid, v, _), qv in zip(part, vecs):
            slot(s, qid)[f"{v}:qemb"] = rank_by(QD, qv)
    if not FAKE:
        del model, tok
    free_gpu()


# ----------------------------- D: bge 재순위 모델 -----------------------------
CE_POOLS = ("dense20", "hybrid", "hyde_f", "ragf", "cand3", "cand4", "triple", "qemb20")
QRR_POOLS = ("qemb20", "triple", "hybrid", "cand4", "cand3")
JUDGE_POOLS = ("cand3", "cand4")


def stage_d() -> None:
    if not FAKE:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(CE_MODEL)
        model = load_fp16(AutoModelForSequenceClassification, CE_MODEL).to(DEV_).eval()
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            sc = RES["ce"].setdefault(s, {}).setdefault(qid, {})
            todo = [i for i in union(s, qid, CE_POOLS) if str(i) not in sc]
            for st in range(0, len(todo), 10):
                part = todo[st:st + 10]
                if FAKE:
                    vals = [float(len(set(q) & set(ITEMS[i].text[:200]))) for i in part]
                else:
                    enc = tok([[q, f"{ITEMS[i].title}. {ITEMS[i].text}"] for i in part], padding=True, truncation=True,
                              max_length=512, return_tensors="pt").to(DEV_)
                    with torch.inference_mode():
                        vals = model(**enc).logits.view(-1).float().cpu().tolist()
                for i, v in zip(part, vals):
                    sc[str(i)] = round(float(v), 4)
            if n % 25 == 0:
                log(f"bge 재순위 {s} {n}/{len(SETS[s])}")
                save()
    if not FAKE:
        del model, tok
    free_gpu()


# ----------------------------- E: Qwen3 재순위 모델 -----------------------------
def stage_e() -> None:
    if not FAKE:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QRR_MODEL, padding_side="left")
        model = load_fp16(AutoModelForCausalLM, QRR_MODEL).to(DEV_).eval()
        yes_id, no_id = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
        prefix = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                  'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        pre = tok.encode(prefix, add_special_tokens=False)
        suf = tok.encode(suffix, add_special_tokens=False)
        RES["meta"]["qrr_yes_no"] = [int(yes_id), int(no_id)]

        def score(q: str, idx: list[int]) -> list[float]:
            texts = [f"<Instruct>: {QTASK}\n<Query>: {q}\n<Document>: {ITEMS[i].title}\n{ITEMS[i].text[:RERANK_CHARS]}"
                     for i in idx]
            enc = tok(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                      max_length=2048 - len(pre) - len(suf))
            for j in range(len(enc["input_ids"])):
                enc["input_ids"][j] = pre + enc["input_ids"][j] + suf
            batch = tok.pad(enc, padding=True, return_tensors="pt").to(DEV_)
            with torch.inference_mode():
                logits = model(**batch).logits[:, -1, :].float()
            two = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1)
            return torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().cpu().tolist()
    else:
        def score(q: str, idx: list[int]) -> list[float]:
            return [len(set(q) & set(ITEMS[i].title)) / 10.0 for i in idx]
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            sc = RES["qrr"].setdefault(s, {}).setdefault(qid, {})
            todo = [i for i in union(s, qid, QRR_POOLS) if str(i) not in sc]
            for st in range(0, len(todo), 4):
                part = todo[st:st + 4]
                for i, v in zip(part, score(q, part)):
                    sc[str(i)] = round(float(v), 5)
            if n % 10 == 0:
                log(f"Qwen3 재순위 {s} {n}/{len(SETS[s])}")
                save()
    if not FAKE:
        del model, tok
    free_gpu()


# ----------------------------- F: LLM 채점(생성 모델) -----------------------------
def judge_score(question: str, item) -> float:
    if FAKE:
        return float(len(set(question) & set(item.text[:300])))
    tok, torch_ = GEN._tok, GEN._torch
    user = JUDGE_PROMPT.format(q=question, title=item.title, text=item.text[:RERANK_CHARS])
    enc = tok(chat_prompt(user), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    with torch_.inference_mode():
        logits = GEN._model(**enc).logits[0, -1].float()
    return float(logits[YES_ID] - logits[NO_ID])


def stage_f() -> None:
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            sc = RES["judge"].setdefault(s, {}).setdefault(qid, {})
            for i in union(s, qid, JUDGE_POOLS):
                if str(i) not in sc:
                    load_gen()
                    sc[str(i)] = round(judge_score(q, ITEMS[i]), 4)
            if n % 10 == 0:
                log(f"LLM 채점 {s} {n}/{len(SETS[s])}")
                save()
    unload_gen()


stage("A_bge", stage_a)
stage("B_rewrite", stage_b)
stage("C_qwen_embed", stage_c)
stage("D_bge_rerank", stage_d)
stage("E_qwen_rerank", stage_e)
stage("F_llm_judge", stage_f)
RES["meta"]["seconds"] = RES["meta"].get("seconds", 0) + round(time.time() - T0)
save()
print("단계:", json.dumps(RES["status"], ensure_ascii=False))
print("dev 확인:", json.dumps(RES.get("dev_check", {}), ensure_ascii=False))
print("저장한 곳:", OUT_JSON)
print("<<<KORE_V4_BEGIN>>>")
print(json.dumps(RES, ensure_ascii=False, separators=(",", ":")))
print("<<<KORE_V4_END>>>")

