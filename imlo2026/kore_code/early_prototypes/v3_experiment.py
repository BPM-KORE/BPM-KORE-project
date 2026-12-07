# Extracted verbatim from the single code cell of notebooks/v3_experiment.ipynb (Colab/Kaggle notebook).
# ============================================================================
# KORE v3 실험 셀 (2026-11-17) — Colab 단일 셀. T4 런타임에서 "모두 실행".
#
# 무엇을 재나: 새로 만든 문항(AI 작성, 일반인 질문 + 전문가 질문 짝)에서
#   기본 RAG / 센 RAG / 재순위 RAG(표준 재순위 모델) / KORE v2 / KORE v3 를 한 번에 비교한다.
#   사람이 쓴 14문항도 같이 돌린다(이제는 연습용 자료다).
# KORE v3 = 근거 재작성 후보(RRF 상위 20) → [후보 순위 + LLM 채점 순위]를 다시 RRF → 상위 3 → 새 답변 지시문.
# 이 셀은 채점하지 않는다. 순위·재작성·점수·답만 남긴다. Drive 마운트 없음, 비밀키 없음, 유료 API 없음.
# 예상 시간: T4에서 55분 안팎. 검색 단계가 끝나면 중간 결과(PART1)를 먼저 찍는다.
# ============================================================================
from __future__ import annotations

import json
import os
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
OUT_JSON = os.environ.get("KORE_OUT", "/content/kore_v3_result.json")
DENSE_MODEL = "BAAI/bge-m3"
CE_MODEL = "BAAI/bge-reranker-v2-m3"
DEPTH, POOL, RRF_K = 30, 20, 60
NEW_CAP, REWRITE_CAP = 256, 160
GROUND_DOCS, GROUND_CHARS, RERANK_CHARS = 8, 220, 1500
N_GEN = 40                      # 답을 만드는 새 문항 수(목록의 앞에서부터. 목록은 미리 섞어 두었다)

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
AUTH_EXP = [
    ("A01", "개인정보 보호법상 개인정보가 유출되었으나 정보주체의 피해가 경미한 경우, 과징금 부과·면제 기준과 과징금 외에 적용될 수 있는 제재는 무엇인가?"),
    ("A02", "개인정보 보호법 및 시행령상 개인정보 유출 시 개인정보처리자가 정보주체에게 하는 유출 통지의 시기·방법·통지 사항과 보호위원회 신고 절차는 무엇인가?"),
    ("A03", "개인정보 보호법의 개인정보 정의상, 닉네임처럼 그 자체로는 특정 개인을 알아볼 수 없더라도 다른 정보와 쉽게 결합하여 알아볼 수 있는 정보는 개인정보에 해당하는가?"),
    ("A04", "개인정보 보호법상 고정형 영상정보처리기기(폐쇄회로 텔레비전)로 촬영·저장된 영상은 개인을 알아볼 수 있는 경우 개인정보에 해당하는가?"),
    ("A05", "공공기관의 정보공개에 관한 법률상 비공개 대상 정보 중 공개될 경우 사생활의 비밀 또는 자유를 침해할 우려가 있는 개인에 관한 정보는, 공익을 위하여 필요한 경우와 어떻게 구별하여 비공개할 수 있는가?"),
    ("A06", "정보통신공사업법상 정보통신기술자의 정의와 자격 인정 요건·절차는 무엇인가?"),
    ("A07", "정보통신공사업법상 공사업자가 시공관리 부실로 타인에게 손해를 입힌 경우의 손해배상책임과 손해배상 보험·공제 가입 의무는 어떻게 규정되어 있는가?"),
    ("A08", "공공기관이 개인정보처리자인 경우, 개인정보 보호법 및 시행령상 개인정보 유출 시 취해야 하는 정보주체 통지, 보호위원회 신고, 피해 최소화 조치는 무엇인가?"),
    ("A09", "전자정부법 및 시행령상 행정기관등의 정보시스템 장애 예방·대응·복구와 장애상황 통보 및 사후관리 절차는 어떻게 규정되어 있는가?"),
    ("A10", "공공기관 간 개인정보 공유의 법적 근거로서, 전자정부법상 행정정보 공동이용과 개인정보 보호법상 개인정보의 목적 외 이용·제3자 제공 요건은 무엇인가?"),
    ("A11", "공공데이터의 제공 및 이용 활성화에 관한 법률상 저작권법 등에 따른 제3자의 권리가 포함된 공공데이터는 제공대상에서 어떻게 취급되며, 이를 이용한 자의 책임은 어떻게 되는가?"),
    ("A12", "공공데이터의 제공 및 이용 활성화에 관한 법률 및 시행령상 공표된 제공대상 외의 공공데이터에 대한 제공신청은 어떤 신청서와 절차로 하는가?"),
    ("A13", "공공기관의 운영에 관한 법률상 공기업 임원의 임면 절차, 임기, 임원추천위원회, 결격사유는 어떻게 규정되어 있는가?"),
    ("A14", "공공기관의 운영에 관한 법률상 채용비위가 발생한 경우 수사·감사 의뢰, 채용비위 행위자 명단 공개, 관련자 합격취소 등의 조치는 어떻게 규정되어 있는가?"),
]
SYN = json.loads(r'''[{"qid": "S001", "gold": "law_foia_decree_020", "lay": "논문 때문에 관공서 자료 복사하는데 학생은 비용 깎아주는 거 있나요?", "exp": "공공기관의 정보공개에 관한 법률 시행령 제17조에 따라 학생이나 비영리단체가 정보공개 수수료를 감면받을 수 있는 경우는 언제입니까?"}, {"qid": "S002", "gold": "law_pipa_070", "lay": "여러 회사 내 정보 한곳에 모아주는 서비스 창업하려면 허가 받아야 돼?", "exp": "개인정보 보호법 제35조의3에서 개인정보관리 전문기관이 되려면 어떤 요건을 갖춰 지정을 받아야 하며, 전문기관이 해서는 안 되는 행위는 무엇인가?"}, {"qid": "S003", "gold": "law_ictconstruction_027", "lay": "건물 지을 때 인터넷 배선 공사도 시공사 한곳에 다 맡겨도 되나요?", "exp": "정보통신공사업법 제25조에 따라 정보통신공사를 건설공사나 전기공사와 분리하여 도급해야 하는가, 예외는 무엇인가?"}, {"qid": "S004", "gold": "law_ictconstruction_026", "lay": "통신 배선 공사비 적정한지 따져볼 정부 기준 같은 게 있을까?", "exp": "정보통신공사업법상 과학기술정보통신부장관은 공사비 산정기준을 어떻게 마련하여 발주자가 이용하게 할 수 있는가?"}, {"qid": "S005", "gold": "law_ictconstruction_024", "lay": "면허 있는 지인 이름 빌려서 통신공사 따내면 문제 되나요?", "exp": "정보통신공사업법 제24조에 따라 공사업자가 타인에게 자기의 상호를 사용하여 공사를 시공하게 하거나 등록증을 빌려줄 수 있습니까?"}, {"qid": "S006", "gold": "law_foia_021", "lay": "구청 안내책자 같은 것도 매번 서류로 공개신청 해야 돼요? 창구에서 바로 못 받나", "exp": "공공기관의 정보공개에 관한 법률 제16조에 따라 정식 청구 절차 없이 즉시 또는 말로 공개해야 하는 정보에는 어떤 것이 있습니까?"}, {"qid": "S007", "gold": "law_ictconstruction_062", "lay": "시청 직원이 장부랑 현장 자재 보겠다는데 꼭 보여줘야 하나요?", "exp": "정보통신공사업법상 시ㆍ도지사는 공사업자에게 어떤 보고·자료 제출을 명하거나 조사·검사를 할 수 있는가?"}, {"qid": "S008", "gold": "law_foia_020", "lay": "공공기관 자료를 종이 말고 파일로 달라고 하면 꼭 그렇게 해줘야 하나?", "exp": "공공기관의 정보공개에 관한 법률 제15조에 따르면, 청구인이 전자적 형태의 공개를 요청하면 공공기관은 반드시 따라야 하는가?"}, {"qid": "S009", "gold": "law_ictconstruction_029", "lay": "건물주가 공사대금 보증을 안 해주는데 공사 중단해도 되나요? 손해배상 물어야 하나", "exp": "정보통신공사업법 제26조의2에 따라 발주자가 공사대금 지급보증이나 담보 제공을 하지 않으면 수급인은 공사를 중지하거나 도급계약을 해지할 수 있습니까?"}, {"qid": "S010", "gold": "law_pubinst_075", "lay": "공기업 감사하는 사람한테 돈 주려고만 해도 처벌받나요? 받은 돈은 어떻게 돼요?", "exp": "공공기관의 운영에 관한 법률 제55조에 따라 감사나 회계감사인이 직무와 관련해 부정한 청탁을 받고 금품을 받으면 어떤 처벌을 받는가?"}, {"qid": "S011", "gold": "law_pipa_decree_131", "lay": "개인정보 관리 잘못해서 벌 받게 됐는데 가게 이름 공개되기 전에 해명할 기회 있나요?", "exp": "개인정보 보호법 시행령 제61조에 따라 개인정보 보호위원회가 처분을 받은 자의 위반행위를 공표하거나 공표를 명하기 전에 그 상대방에게 어떤 절차를 보장해야 하는가?"}, {"qid": "S012", "gold": "law_pipa_decree_101", "lay": "대출이 자동심사로 거절됐는데 이유 설명해달라고 하거나 다시 봐달라고 하는 방법은?", "exp": "개인정보 보호법 시행령 제44조의2에 따라 정보주체는 자동화된 결정에 대해 어떤 내용의 설명이나 검토를 요구할 수 있고, 어떤 방법과 절차를 따라야 하는가?"}, {"qid": "S013", "gold": "law_pipa_036", "lay": "회사가 내 정보 어디에 썼는지 먼저 알려줘야 하는거 아님?", "exp": "개인정보 보호법 제20조의2에 따라 개인정보처리자는 정보주체에게 개인정보 이용ㆍ제공 내역을 주기적으로 통지해야 합니까?"}, {"qid": "S014", "gold": "law_egov_decree_011", "lay": "모바일 신분증으로 운전면허증이나 외국인등록증도 폰에 넣을 수 있어?", "exp": "전자정부법 시행령상 모바일신분증으로 발급받을 수 있는 신분증의 종류는 무엇인가?"}, {"qid": "S015", "gold": "law_ictconstruction_017", "lay": "통신 공사 업체 등록하고 받아야 하는 교육, 언제까지 받아야 하고 대표만 받으면 돼?", "exp": "정보통신공사업법 제14조의3에 따라 공사업을 등록한 자는 언제까지 어떤 교육을 이수해야 하며 법인은 누가 받아야 하는가?"}, {"qid": "S016", "gold": "law_pubinst_004", "lay": "정부 돈 얼마나 받아야 공공기관이 되는 건가요? 안 되는 곳도 있어요?", "exp": "공공기관의 운영에 관한 법률 제4조에 따라 공공기관으로 지정될 수 있는 기관의 요건과 지정할 수 없는 기관은 무엇인가?"}, {"qid": "S017", "gold": "law_ictconstruction_031", "lay": "가게 통신 공사 면허 없는 지인한테 싸게 맡겨도 돼?", "exp": "정보통신공사업법 제29조에 따라 발주자와 수급인은 정보통신공사를 누구에게 도급 또는 하도급해야 하는가?"}, {"qid": "S018", "gold": "law_foia_decree_005", "lay": "구청 같은 데서 기관장 접대비 이런건 시민이 달라고 안 해도 미리 올려야 돼?", "exp": "정보공개법 시행령 제4조에 따라 공공기관이 사전적으로 공개해야 하는 정보에는 어떤 것들이 포함되는가?"}, {"qid": "S019", "gold": "law_opendata_033", "lay": "공공데이터 달라고 했다가 거절당했는데 이의 제기는 며칠 안에 해야 하고 결과는 언제 나와?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제31조에 따라 공공데이터 제공거부를 받은 자는 처분일부터 며칠 이내에 분쟁조정을 신청할 수 있습니까?"}, {"qid": "S020", "gold": "law_foia_009", "lay": "관청에 무슨 자료가 있는지 모르겠는데 목록 같은 거 공개해야 하는 거 아닌가?", "exp": "정보공개법 제8조에 따라 공공기관은 보유·관리하는 정보의 목록을 어떻게 작성하여 공개해야 하는가?"}, {"qid": "S021", "gold": "law_egov_077", "lay": "관공서 전산 시스템 검사하는 일 하고 싶은데 개인도 등록 가능한가요? 등록은 어디서 하는지", "exp": "전자정부법 제58조에 따라 정보시스템 감리를 하려는 자는 어떤 요건을 갖추어 누구에게 법인으로 등록해야 하며, 등록사항을 바꿀 때는 어떻게 해야 합니까?"}, {"qid": "S022", "gold": "law_egov_040", "lay": "공공기관 직원도 재택근무 할 수 있나요?", "exp": "전자정부법 제32조에 따라 행정기관등의 장은 소속 직원에게 특정한 근무장소 없이 온라인 원격근무를 하게 할 수 있습니까?"}, {"qid": "S023", "gold": "law_opendata_014", "lay": "정부 공개자료로 앱 만들어서 창업하면 나라에서 지원해주는 거 있나요?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제14조에 따라 정부가 공공데이터를 활용한 창업자를 지원할 수 있습니까?"}, {"qid": "S024", "gold": "law_ictconstruction_039", "lay": "하청업체가 도면이랑 다르게 공사하는데 업체 바꾸라고 요구할 수 있나요?", "exp": "정보통신공사업법 제32조에 따라 발주자는 하수급인이 설계도서대로 시공하지 않을 때 수급인에게 하수급인의 변경을 요구할 수 있고, 수급인이 따르지 않으면 도급을 해지할 수 있습니까?"}, {"qid": "S025", "gold": "law_pipa_decree_103", "lay": "앱이 자동으로 나를 판단하는 거면 회사가 그 기준을 공개해야 하는 거야?", "exp": "개인정보 보호법 시행령 제44조의4에 따라 개인정보처리자가 자동화된 결정의 기준과 절차를 공개할 때 포함해야 할 사항과 공개 방법은 무엇인가?"}, {"qid": "S026", "gold": "law_ictconstruction_020", "lay": "돌아가신 아버지 통신공사 회사 물려받으려면 어디 신고해야 하나요? 그동안 일해도 되나요", "exp": "정보통신공사업법 제17조에 따라 공사업자가 사망한 경우 상속인은 어떤 절차를 거쳐 공사업자의 지위를 승계하며, 신고가 수리되기 전 기간은 어떻게 보는가?"}, {"qid": "S027", "gold": "law_egov_019", "lay": "공공기관 사이트 자료로 돈 벌고 있는데 기관이 사용료 내라고 할 수 있나요?", "exp": "전자정부법 제13조에 따라 행정기관은 인터넷으로 제공하는 행정정보에 대해 수수료를 받을 수 있는가?"}, {"qid": "S028", "gold": "law_ictconstruction_073", "lay": "허가 받으려고 낸 회사 재무자료를 공무원이 남한테 말해도 되나요? 퇴직 후에도요", "exp": "정보통신공사업법상 공무원이 직무상 알게 된 공사업자의 재산 및 업무 상황을 누설해도 됩니까?"}, {"qid": "S029", "gold": "law_opendata_012", "lay": "시청 공공데이터에 오류가 있으면 누구한테 물어봐야 하는지, 담당자 이름은 어디서 확인함?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률상 공공기관의 장은 공공데이터제공책임관을 임명하고 어떻게 공표해야 하며, 그 책임관은 어떤 업무를 담당합니까?"}, {"qid": "S030", "gold": "law_pipa_051", "lay": "가린 고객 데이터 분석하다가 누군지 알아볼 수 있게 됐는데 이거 써도 돼?", "exp": "개인정보 보호법 제28조의5에 따라 가명정보를 처리하는 자가 특정 개인을 알아볼 수 있는 정보가 생성되면 어떻게 해야 하는가?"}, {"qid": "S031", "gold": "law_foia_decree_003", "lay": "외국인 유학생도 한국 관공서에 자료 공개 요청할 수 있나요", "exp": "공공기관의 정보공개에 관한 법률 시행령 제3조에 따라 정보공개를 청구할 수 있는 외국인의 범위는 어떻게 되는가?"}, {"qid": "S032", "gold": "law_ictconstruction_078", "lay": "통신공사 업체 등록하고 준공검사 받을 때 수수료 내야 하는 경우는?", "exp": "정보통신공사업법 제73조에 따라 수수료를 납부해야 하는 경우는 어떤 때인가?"}, {"qid": "S033", "gold": "law_pipa_007", "lay": "개인정보 침해 신고 받는 위원회는 어느 부처 소속이고 독립적으로 움직이는 곳인가요?", "exp": "개인정보 보호법상 개인정보 보호위원회는 어느 기관에 소속되며 어떤 지위를 가집니까?"}, {"qid": "S034", "gold": "law_pipa_028", "lay": "개인정보 보호의 날 같은 공식 기념일 있나요? 있으면 언제고 무슨 행사 해요?", "exp": "개인정보 보호법 제13조의2에 따라 개인정보 보호의 날은 언제로 지정되어 있습니까?"}, {"qid": "S035", "gold": "law_foia_022", "lay": "관청 자료 복사비랑 우편비는 누가 내? 좋은 목적이면 깎아주기도 하나", "exp": "공공기관의 정보공개에 관한 법률 제17조에 따라 정보공개 청구인이 부담하는 비용의 범위는 어디까지이며, 감면이 가능한 경우는 어떤 때입니까?"}, {"qid": "S036", "gold": "law_ictconstruction_055", "lay": "통신공사 소규모 업체끼리 보증도 서고 돈도 빌려주는 조합 만들려면 누구 허가 받아야 해?", "exp": "정보통신공사업법상 공사업자는 어떤 목적으로 누구의 인가를 받아 정보통신공제조합을 설립할 수 있습니까?"}, {"qid": "S037", "gold": "law_pubinst_014", "lay": "공공기관 직원 연봉이나 복지 같은 정보는 어디서 볼 수 있어요?", "exp": "공공기관의 운영에 관한 법률 제11조에 따라 공공기관이 공시해야 하는 사항에는 어떤 것이 있으며, 어떤 방법으로 공시해야 합니까?"}, {"qid": "S038", "gold": "law_ictconstruction_013", "lay": "공사하는 회사의 자회사가 그 공사 감독까지 맡아도 괜찮은 건가요", "exp": "정보통신공사업법 제12조에 따라 공사업자와 용역업자가 어떤 관계이면 해당 공사의 공사와 감리를 함께 할 수 없는가?"}, {"qid": "S039", "gold": "law_pubinst_005", "lay": "공기업 준정부기관 기타공공기관 나누는 기준은?", "exp": "공공기관의 운영에 관한 법률 제5조에 따라 공기업, 준정부기관, 기타공공기관은 어떤 기준으로 구분되어 지정되는가?"}, {"qid": "S040", "gold": "law_foia_017", "lay": "정보공개 심사하는 위원이 상대 기관 사람 친척이면 빼달라고 할 수 있나요", "exp": "공공기관의 정보공개에 관한 법률상 정보공개 심의회 위원은 어떤 경우에 제척되며, 당사자는 기피 신청을 할 수 있습니까?"}, {"qid": "S041", "gold": "law_pubinst_022", "lay": "공공기관 이사회 안건은 몇 명 찬성해야 통과되나요? 이해관계 있는 이사도 투표 가능한가요", "exp": "공공기관의 운영에 관한 법률 제19조에 따라 이사회는 어떻게 소집되고, 안건에 특별한 이해관계가 있는 이사는 의결에 참여할 수 있는가?"}, {"qid": "S042", "gold": "law_opendata_decree_016", "lay": "공공데이터로 창업하면 사무실이나 투자 연결해주는 지원 제도 있어?", "exp": "공공데이터법 시행령상 행정안전부장관은 공공데이터를 활용하는 기업에 어떤 행정적·재정적 지원을 할 수 있습니까?"}, {"qid": "S043", "gold": "law_foia_decree_004", "lay": "정보공개 담당자 교육은 일 년에 몇 번 하고 꼭 집합교육으로 들어야 하나요?", "exp": "정보공개법 시행령상 공공기관은 정보공개 제도에 관한 교육을 얼마나 자주, 어떤 방법으로 실시해야 하는가?"}, {"qid": "S044", "gold": "law_ictconstruction_038", "lay": "하청업체가 실력 없어 보이고 금액도 너무 싼데 발주자가 바꾸라고 할 수 있을까", "exp": "정보통신공사업법 제31조의6에 따라 발주자는 어떤 경우에 하수급인의 시공능력이나 하도급계약의 적정성을 심사하고, 부적정하면 어떤 조치를 할 수 있는가?"}, {"qid": "S045", "gold": "law_egov_015", "lay": "식당 위생 관련 안내 같은 건 관공서가 인터넷에도 꼭 올려야 하나요?", "exp": "전자정부법상 행정기관등의 장은 어떤 행정정보를 별도로 인터넷을 통해 국민에게 제공해야 합니까?"}, {"qid": "S046", "gold": "law_foia_008", "lay": "나라에서 하는 큰 사업 진행상황은 신청 안해도 알아서 공개해줘야 하는 거 아닌가?", "exp": "정보공개법 제7조에 따라 공공기관이 공개 범위·주기·시기·방법을 미리 정하여 정기적으로 공개해야 하는 정보는 무엇인가?"}, {"qid": "S047", "gold": "law_ictconstruction_075", "lay": "사장 빚 때문에 공사대금 통장 묶이면 우리 월급 몫도 같이 묶이나요?", "exp": "정보통신공사업법 제71조의2에 따라 공사업자가 도급받은 공사대금 중 근로자 임금에 해당하는 금액은 압류가 금지됩니까?"}, {"qid": "S048", "gold": "law_ictconstruction_043", "lay": "건물에 통신설비 공사할때 시작 전에 관청에 신고해야 하나? 끝나면 바로 써도 돼?", "exp": "정보통신공사업법 제36조에 따라 대통령령으로 정하는 공사의 발주자는 착공 전과 공사 완료 후에 각각 어떤 확인이나 검사를 받아야 하는가?"}, {"qid": "S049", "gold": "law_foia_decree_002", "lay": "학교나 보조금 받는 복지단체한테도 정보공개 요청할 수 있어?", "exp": "정보공개법 시행령 제2조에 따라 정보공개 대상 공공기관에 포함되는 학교, 특수법인, 보조금 수령 단체의 범위는 어떻게 되는가?"}, {"qid": "S050", "gold": "law_ictconstruction_065", "lay": "하청 대금 늦게 주고 기술자도 안 뒀으면 관청에서 시정하라고 할 수 있어?", "exp": "정보통신공사업법 제65조에 따라 시ㆍ도지사가 공사업자에게 시정명령을 할 수 있는 사유에는 어떤 것이 있는가?"}, {"qid": "S051", "gold": "law_ictconstruction_071", "lay": "영업정지나 허가 취소 전에 내 얘기 들어볼 기회는 꼭 줘야 하는 건가요", "exp": "정보통신공사업법상 공사업 등록취소나 영업정지 처분을 하기 전에 과학기술정보통신부장관 또는 시ㆍ도지사는 청문을 해야 합니까?"}, {"qid": "S052", "gold": "law_egov_decree_044", "lay": "공무원인데 현장 점검 업무도 있으면 재택근무 신청 못 하나요?", "exp": "전자정부법 시행령상 중앙행정기관등의 장이 소속 직원에게 온라인 원격근무를 하게 할 수 없는 업무는 무엇입니까?"}, {"qid": "S053", "gold": "law_foia_007", "lay": "자료 보여달라 했는데 공무원이 이유없이 계속 미루다 안된다고만 하면 이래도 되나요", "exp": "공공기관의 정보공개에 관한 법률 제6조의2에 따라 정보공개 담당자가 해서는 안 되는 행위는 무엇입니까?"}, {"qid": "S054", "gold": "law_ictconstruction_036", "lay": "통신공사 하청인데 원청이 돈 받고도 안 줌. 며칠 안에 줘야 하는 거야?", "exp": "정보통신공사업법 제31조의4에 따라 수급인은 발주자로부터 준공금이나 기성금을 받은 날부터 며칠 이내에 하수급인에게 하도급대금을 지급해야 합니까?"}, {"qid": "S055", "gold": "law_pubinst_020", "lay": "공기업에서 임원 월급이나 큰 지출은 사장 혼자 정하는건가요 회의에서 정하나요", "exp": "공공기관의 운영에 관한 법률상 공기업·준정부기관의 이사회는 어떤 사항을 심의·의결하며, 기관장은 무엇을 이사회에 보고해야 합니까?"}, {"qid": "S056", "gold": "law_ictconstruction_067", "lay": "통신공사 업체인데 영업정지 대신 돈으로 내고 끝낼 수 있나요? 최대 얼마인가요", "exp": "정보통신공사업법 제66조의2에 따라 영업정지 처분을 갈음하여 과징금을 부과할 수 있는 경우와 그 상한액은 어떻게 되는가?"}, {"qid": "S057", "gold": "law_pipa_decree_059", "lay": "해외 회사인데 한국에 개인정보 담당 대리인 꼭 둬야 해? 이용자 몇 명부터 해당돼?", "exp": "개인정보 보호법 시행령 제32조의3에 따라 국내대리인을 지정해야 하는 자의 기준(매출액·정보주체 수)은 무엇인가?"}, {"qid": "S058", "gold": "law_pipa_064", "lay": "개인정보 관리 인증 받았는데 몇 년 유효하고 언제 취소되는지 궁금해요", "exp": "개인정보 보호법 제32조의2에 따른 개인정보 보호 인증의 유효기간은 얼마이며, 어떤 경우에 인증이 취소되는가?"}, {"qid": "S059", "gold": "law_pipa_decree_083", "lay": "병원기록이랑 통신요금, 전기 가스 사용량 한번에 내가 받아올 수 있을까?", "exp": "개인정보 보호법 시행령 제42조의4에 따라 정보주체는 어떤 개인정보를 본인이나 개인정보관리 전문기관에 전송하도록 요구할 수 있고 제외되는 정보는 무엇인가?"}, {"qid": "S060", "gold": "law_ictconstruction_080", "lay": "통신공사를 다른 업체에 통째로 넘기거나 남의 자격증 빌려 쓰면 처벌 어떻게 받아요?", "exp": "정보통신공사업법 제75조에 따라 어떤 행위를 하면 1년 이하의 징역 또는 1천만원 이하의 벌금에 처해지는가?"}, {"qid": "S061", "gold": "law_opendata_decree_020", "lay": "나라에서 푼 데이터에 틀린 값이 있으면 어디에 말해야 고쳐주나요?", "exp": "공공데이터법 시행령 제16조에 따라 이용자는 공공데이터 포털에서 공공데이터의 오류나 이용 불편사항을 신고할 수 있습니까?"}, {"qid": "S062", "gold": "law_opendata_016", "lay": "내가 만든 앱이랑 거의 똑같은 걸 정부가 또 만들어도 되는 건가", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제15조의2에 따라 공공기관이 민간이 제공하는 서비스와 중복되거나 유사한 서비스를 개발ㆍ제공할 수 있는가?"}, {"qid": "S063", "gold": "law_pubinst_043", "lay": "공기업 계약 제대로 안 지키면 입찰 최대 몇년 막히나요 돈 내고 피할 수 있나", "exp": "공공기관의 운영에 관한 법률 제39조에 따라 공기업ㆍ준정부기관의 장은 계약질서위반행위를 한 부정당업자에게 입찰참가자격을 최대 몇 년까지 제한할 수 있습니까?"}, {"qid": "S064", "gold": "law_pipa_092", "lay": "내 정보 문제로 조정 신청했는데 회사가 먼저 소송 걸면 내 신청은 어떻게 돼?", "exp": "개인정보 보호법 제48조에 따라 분쟁조정위원회가 조정을 거부하거나 진행 중인 조정을 중지하는 경우는 언제인가?"}, {"qid": "S065", "gold": "law_ictconstruction_079", "lay": "지인 통신공사 면허 빌려서 공사해도 될까? 등록 없이 하면 처벌은 어떻게 돼?", "exp": "정보통신공사업법 제74조에 따라 타인에게 등록증을 빌려주거나 무등록으로 공사업을 경영한 자에 대한 벌칙은 무엇인가?"}, {"qid": "S066", "gold": "law_ictconstruction_081", "lay": "통신 공사를 무면허 업자한테 맡기거나 현장에 기술자 안 두면 처벌 어느 정도야?", "exp": "정보통신공사업법 제76조는 어떤 행위를 한 자에게 500만원 이하의 벌금을 규정하는가?"}, {"qid": "S067", "gold": "law_opendata_034", "lay": "데이터 공개 거절돼서 낸 신청에 해결안 왔는데 답 안하면 어떻게 되고 받아들이면 효력은 어느정도야?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제32조에 따라 분쟁조정위원회가 조정안을 제공한 경우, 당사자가 수락 여부를 회신하지 않으면 어떻게 처리되며 조정의 효력은 어떠한가?"}, {"qid": "S068", "gold": "law_egov_099", "lay": "동의 안 받고 개인정보 쓰면 벌금 최대 얼마고 누가 걷는 건가요", "exp": "전자정부법 제78조에 따라 정보주체의 사전동의를 받지 않은 자에게는 얼마 이하의 과태료가 부과되며 누가 이를 부과ㆍ징수합니까?"}, {"qid": "S069", "gold": "law_ictconstruction_046", "lay": "건물 통신설비 점검 업체한테 맡겨도 돼? 기록은 구청에 내야 하나", "exp": "정보통신공사업법 제37조의3에 따라 일정 규모 이상 건축물의 관리주체는 정보통신설비의 성능점검을 하고 점검기록을 보존해야 합니까?"}, {"qid": "S070", "gold": "law_foia_decree_018", "lay": "공공기관에 신청한 내 자료를 가족이 대신 받으러 가도 되나요? 뭘 챙겨가야 해요?", "exp": "정보공개법 시행령상 정보를 공개할 때 공공기관은 청구인 본인 또는 대리인임을 어떻게 확인해야 하는가?"}, {"qid": "S071", "gold": "law_opendata_decree_032", "lay": "관공서 데이터 대량으로 받을 때 돈 내야 하나요? 얼마로 정해지는지도 궁금해요", "exp": "공공데이터법 시행령 제28조에 따라 공공기관이 이용자에게 공공데이터 제공 비용을 부담시킬 때 무엇을 고려하고 어떤 방법으로 납부하는가?"}, {"qid": "S072", "gold": "law_egov_decree_010", "lay": "온라인 민원 신청할때 신분증 사진이나 등본 꼭 올려야 하나요 다른 본인확인 방법은 없나", "exp": "전자정부법 시행령 제12조에 따라 중앙행정기관등이 전자정부서비스 이용자의 신원을 확인할 때 신분증명서나 주민등록등본 제출을 요구할 수 있는가?"}, {"qid": "S073", "gold": "law_pipa_decree_054", "lay": "쇼핑몰 고객정보 안내문 홈페이지 말고 어디 올려도 돼?", "exp": "개인정보 보호법 시행령 제31조에 따라 개인정보처리자는 개인정보 처리방침을 어디에 어떻게 공개해야 합니까?"}, {"qid": "S074", "gold": "law_pipa_069", "lay": "쇼핑몰이나 은행에 있는 내 거래기록 나한테 보내달라고 요구할 수 있어? 나중에 취소도 되나", "exp": "개인정보 보호법 제35조의2에 따라 정보주체는 어떤 요건의 개인정보를 자신 또는 개인정보관리 전문기관에 전송하도록 요구할 수 있습니까?"}, {"qid": "S075", "gold": "law_egov_decree_015", "lay": "도로공사나 단수 일정 관청이 인터넷에 꼭 올려야 하나요", "exp": "전자정부법 시행령 제14조에서 행정기관이 인터넷으로 국민에게 제공해야 하는 행정정보에는 어떤 것들이 포함되는가?"}, {"qid": "S076", "gold": "law_foia_decree_015", "lay": "자료 공개한다고 해놓고 날짜를 안 알려주는데 언제까지 알려줘야 하나요? 안 가져가면 어떻게 돼요", "exp": "공공기관의 정보공개에 관한 법률 시행령상 공공기관은 정보공개 결정 후 공개 일시를 언제까지 어떻게 통지해야 하며, 청구인이 응하지 않으면 어떻게 됩니까?"}, {"qid": "S077", "gold": "law_egov_decree_027", "lay": "다른 기관에 전자 공문 보낼 때 담당자 정보는 어디까지 적어야 돼?", "exp": "전자정부법 시행령 제21조에 따라 중앙행정기관등의 장이 발송하는 전자문서에 밝혀야 할 사항은 무엇인가?"}, {"qid": "S078", "gold": "law_ictconstruction_051", "lay": "통신공사 업체 사장들끼리 협회 만들려면 허가 받아야 하나요", "exp": "정보통신공사업법상 공사업자는 어떤 절차로 정보통신공사협회를 설립할 수 있는가?"}, {"qid": "S079", "gold": "law_pipa_decree_035", "lay": "드론이나 바디캠으로 동네 촬영할 때 찍는 중이라는 거 어떻게 알려야 함?", "exp": "개인정보 보호법 시행령 제27조의2에 따라 이동형 영상정보처리기기로 촬영할 때 촬영 사실은 어떻게 표시하고 알려야 하는가?"}, {"qid": "S080", "gold": "law_ictconstruction_010", "lay": "감리가 도면이랑 다르다고 공사 중지하라는데 시공업체가 무시해도 되나요?", "exp": "정보통신공사업법 제9조에 따라 감리원은 설계도서에 맞지 않게 시공하는 공사업자에게 재시공이나 공사중지명령을 할 수 있는가?"}, {"qid": "S081", "gold": "law_ictconstruction_064", "lay": "경력 부풀리거나 자격증 취소된 사람도 공사 감독 계속 할 수 있어?", "exp": "정보통신공사업법 제64조의2에 따라 과학기술정보통신부장관이 감리원의 인정을 취소해야 하는 경우는 언제입니까?"}, {"qid": "S082", "gold": "law_opendata_decree_026", "lay": "공공데이터 갑자기 못 쓰게 막혔는데 이유는 알려주나요? 고치면 다시 쓸 수 있어요?", "exp": "공공데이터법 시행령 제22조에 따라 공공데이터 제공이 중단된 이용자가 다시 제공받으려면 어떤 절차를 밟아야 하는가?"}, {"qid": "S083", "gold": "law_foia_decree_007", "lay": "학교나 구청도 결재 문서를 요청 안 해도 인터넷에 공개해야 하는 곳인가요?", "exp": "공공기관의 정보공개에 관한 법률 시행령상 정보공개법 제8조의2에 따른 원문공개 대상기관에는 어떤 기관이 포함됩니까?"}, {"qid": "S084", "gold": "law_ictconstruction_021", "lay": "통신공사 회사 넘길 때 하자 책임이랑 하던 공사도 같이 넘겨야 하나요?", "exp": "정보통신공사업법 제19조에 따라 공사업을 양도하려면 어떤 권리·의무를 양도해야 하며 시공 중인 공사가 있으면 어떤 조건이 필요한가?"}, {"qid": "S085", "gold": "law_ictconstruction_037", "lay": "원청이 망해서 공사비를 못 받았는데 발주처한테 직접 받을 수 있나요?", "exp": "정보통신공사업법 제31조의5에 따라 발주자가 하수급인에게 하도급대금을 직접 지급할 수 있는 경우는 언제인가?"}, {"qid": "S086", "gold": "law_foia_decree_012", "lay": "정보공개 청구 자료가 다른 부서에 있으면 협조 요청은 언제까지 답해달라고 해야 하나요", "exp": "정보공개법 시행령상 정보공개 청구를 처리하는 부서가 다른 부서나 기관의 협조가 필요할 때 어떤 절차를 따르는가?"}, {"qid": "S087", "gold": "law_pubinst_012", "lay": "공공기관 관리하는 정부 위원회 회의록 일반인도 볼 수 있음?", "exp": "공공기관의 운영에 관한 법률상 공공기관운영위원회는 회의록을 작성하여 공개해야 하며 비공개할 수 있는 경우는 언제인가?"}, {"qid": "S088", "gold": "law_pipa_decree_129", "lay": "회사가 개인정보 문제로 큰 돈 물게 됐는데 나눠 내거나 미룰 수 있을까?", "exp": "개인정보 보호법 시행령 제60조의4에 따라 과징금의 납부기한을 연기하거나 분할 납부하게 할 때 기간과 횟수의 상한은 어떻게 되는가?"}, {"qid": "S089", "gold": "law_ictconstruction_030", "lay": "작은 통신공사 업체인데 시공 실력 평가는 어떻게 받는 건가요?", "exp": "정보통신공사업법상 공사업자가 시공능력평가를 받으려면 어떤 절차를 거치며, 과학기술정보통신부장관은 무엇을 평가하여 공시합니까?"}, {"qid": "S090", "gold": "law_ictconstruction_023", "lay": "통신공사 사업자 상호 바꾸거나 폐업할 때 세무서에만 신고하면 끝인가요?", "exp": "정보통신공사업법 제23조에 따라 공사업자가 상호를 변경하거나 공사업을 폐업했을 때 누가 어디에 신고해야 합니까?"}, {"qid": "S091", "gold": "law_ictconstruction_059", "lay": "조합 탈퇴하면 낸 출자금 돌려받을 수 있나 오래 안 챙기면 없어지는지도", "exp": "정보통신공사업법 제49조에 따라 조합이 탈퇴한 조합원의 지분을 취득해야 하는 경우와 청산금 청구권의 소멸시효는 어떻게 됩니까?"}, {"qid": "S092", "gold": "law_opendata_026", "lay": "공공기관이 자료를 스캔 이미지로만 올리는데 컴퓨터가 읽을 수 있는 형식으로 줘야 하는 의무 없어?", "exp": "공공데이터의 제공 및 이용 활성화에 관한 법률 제24조에 따라 공공기관의 장은 공공데이터를 어떤 형태로 정비하도록 노력해야 하는가?"}, {"qid": "S093", "gold": "law_foia_015", "lay": "이미 인터넷에 올라와 있는 자료를 또 신청하면 기관이 그냥 끝내버려도 되나요?", "exp": "공공기관의 정보공개에 관한 법률 제11조의2에 따라 공공기관이 정보공개 청구를 종결 처리할 수 있는 경우는 언제인가?"}, {"qid": "S094", "gold": "law_pipa_078", "lay": "개인정보 유출로 회사 고소하려는데 피해 자료를 회사가 안 주면 법원이 내라고 할 수 있어?", "exp": "개인정보 보호법 제39조의3에 따라 법원은 손해배상소송에서 상대방에게 손해 입증에 필요한 자료의 제출을 명할 수 있는가?"}, {"qid": "S095", "gold": "law_pipa_087", "lay": "개인정보 분쟁조정 신청했는데 결과는 보통 얼마나 걸려요?", "exp": "개인정보 보호법 제44조에 따라 분쟁조정위원회는 조정 신청을 받은 날부터 며칠 이내에 조정안을 작성해야 하며 연장은 어떻게 하는가?"}, {"qid": "S096", "gold": "law_pipa_decree_116", "lay": "개인정보 유출 조정안 맘에 안 드는데 가만있으면 수락한 걸로 돼?", "exp": "개인정보 보호법 시행령 제51조의4에 따라 분쟁조정위원회의 조정안을 거부하려면 며칠 이내에 어떤 방법으로 알려야 하는가?"}, {"qid": "S097", "gold": "law_pubinst_048", "lay": "공기업 사업 예산이 엄청 늘었는데 다시 타당성 따져보는 절차가 있나요", "exp": "공공기관의 운영에 관한 법률 제40조의3에 따라 총사업비가 크게 늘어난 사업은 타당성재조사를 해야 하며, 그 결과는 공개되는가?"}, {"qid": "S098", "gold": "law_foia_034", "lay": "정보공개 청구 답변 기한 셀 때 주말이랑 공휴일도 포함되나요?", "exp": "정보공개법 제29조에 따라 정보공개 여부 결정기간을 계산할 때 공휴일과 토요일은 산입되지 않는가?"}, {"qid": "S099", "gold": "law_ictconstruction_008", "lay": "통신 배선 공사 업체한테 설계까지 같이 맡겨도 되는지 궁금합니다", "exp": "정보통신공사업법 제7조에 따라 발주자는 공사 설계를 용역업자에게 발주해야 하며, 설계도서를 작성한 자는 서명 또는 기명날인을 해야 합니까?"}, {"qid": "S100", "gold": "law_ictconstruction_058", "lay": "폐업하면서 통신공사 조합 지분 다른 사람한테 넘기려면 어떻게 해야 하나요", "exp": "정보통신공사업법 제48조에 따라 협회·조합의 조합원이거나 조합원이었던 자가 지분을 양도할 때 양도 방법과 양수인의 지위는 어떻게 되는가?"}, {"qid": "S101", "gold": "law_foia_decree_021", "lay": "시청이 자료 공개 안 한다는데 이의신청서에 뭐 적어야 함?", "exp": "공공기관의 정보공개에 관한 법률 시행령 제18조에 따라 이의신청은 어떤 사항을 적은 서면으로 해야 하며, 공공기관은 이를 기각할 때 무엇을 밝혀야 합니까?"}, {"qid": "S102", "gold": "law_egov_014", "lay": "세금 고지서 같은 거 폰으로 받아도 종이로 받은 거랑 똑같이 인정돼?", "exp": "전자정부법 제11조에 따라 법령이 종이 고지서·통지서를 요구하는 경우에도 행정기관이 전자문서로 통지할 수 있는가, 그 효력은 어떠한가?"}, {"qid": "S103", "gold": "law_egov_034", "lay": "관공서 사이트에 본인확인 필요한 서류 낼 때 그냥 이메일로 보내도 되나요?", "exp": "전자정부법상 개인이 본인 확인이 필요한 전자문서를 행정기관에 송신하려면 어떤 수단을 이용해야 하는가?"}, {"qid": "S104", "gold": "law_foia_018", "lay": "구청이 자료 공개 거절하면서 이유랑 항의 방법은 안 알려줘도 되는 거야?", "exp": "공공기관의 정보공개에 관한 법률 제13조에 따라 비공개 결정을 할 때 청구인에게 통지해야 할 내용은 무엇인가?"}]''')   # [{"qid","gold","lay","exp"}]

GROUND_PROMPT = (  # 11/16 v2 실행과 같은 문장
    "아래는 일반인이 쓴 질문과, 그 질문으로 전문 문서 모음을 검색해 나온 문서 발췌 {n}개다. "
    "발췌 중에는 질문과 관계없는 것도 섞여 있다.\n"
    "질문에 답하는 데 관련 있는 발췌에서 쓰는 전문 용어를 골라, 같은 내용을 그 분야 전문가가 물을 법한 "
    "질문 한두 문장으로 다시 써라. 관계없는 발췌의 용어는 쓰지 마라. 다시 쓴 질문만 출력하라.\n\n"
    "질문: {q}\n\n발췌:\n{docs}\n\n전문가 질문:"
)
RERANK_PROMPT = (  # 11/16 v2 실행과 같은 문장
    "질문: {q}\n\n문서 제목: {title}\n문서 내용: {text}\n\n"
    "이 문서에 위 질문에 답하는 데 직접 필요한 내용이 들어 있는가? '예' 또는 '아니오'로만 답하라."
)
ANSWER_PROMPT_V3 = (  # 새 답변 지시문(한 가지로 고정)
    "아래 근거만 사용해 질문에 답하라.\n"
    "- 질문은 일반인이 일상어로 쓴 것이다. 질문의 낱말이 근거에 그대로 없어도, 근거의 정의나 규정을 "
    "질문의 상황에 적용해서 답하라.\n"
    "- 먼저 결론을 한 문장으로 말하고, 이어서 근거가 되는 내용을 2~4문장으로 쉽게 설명하라.\n"
    "- 근거 어디에도 관련 내용이 없을 때만 모른다고 답하라.\n\n"
    "{blocks}\n\n질문: {q}\n(같은 질문을 전문 용어로 바꾼 것: {rw})\n답:"
)

RES: dict = {"meta": {"commit": COMMIT, "dense_model": DENSE_MODEL, "ce_model": CE_MODEL, "depth": DEPTH, "pool": POOL,
                      "rrf_k": RRF_K, "new_cap": NEW_CAP, "n_gen": N_GEN, "fake": FAKE},
             "status": {}, "rank": {}, "rewrite": {}, "rel": {}, "ce": {}, "gen": {}}


def save() -> None:
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(RES, fh, ensure_ascii=False)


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


def dump(tag: str) -> None:
    print(f"<<<KORE_V3_{tag}_BEGIN>>>")
    print(json.dumps(RES, ensure_ascii=False, separators=(",", ":")))
    print(f"<<<KORE_V3_{tag}_END>>>", flush=True)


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

from kore.generation import ExtractiveGenerator, GeneratorSpec  # noqa: E402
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
    "lay": AUTH_LAY, "exp": AUTH_EXP,
    "slay": [(x["qid"], x["lay"]) for x in SYN], "sexp": [(x["qid"], x["exp"]) for x in SYN],
}
LAY_SETS = ("lay", "slay")
RES["meta"]["n_items"] = len(ITEMS)
RES["meta"]["n_syn"] = len(SYN)

HAS_GPU = False
if not FAKE:
    import torch  # noqa: E402
    HAS_GPU = bool(torch.cuda.is_available())
    RES["meta"]["gpu"] = torch.cuda.get_device_name(0) if HAS_GPU else "none"
log(f"문서 {len(ITEMS)}개, dev {len(DEV)}, 사람 문항 {len(AUTH_LAY)}, 새 문항 {len(SYN)}, GPU: {RES['meta'].get('gpu', 'fake')}")


class _FakeEncoder:
    name = "fake-encoder"

    def encode(self, texts, kind):
        out = []
        for t in texts:
            v = [0.0] * 64
            for i in range(len(t) - 1):
                v[(ord(t[i]) * 31 + ord(t[i + 1])) % 64] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


ENC = None
D = None


def bm25_rank(text: str) -> list[int]:
    return [ID2I[c.id] for c in BM25.retrieve(text, k=DEPTH)]


def dense_rank(text: str) -> list[int]:
    q = np.asarray(ENC.encode([text], "query")[0], dtype=np.float32)
    s = D @ q
    order = np.lexsort((np.arange(len(s)), -s))[:DEPTH]
    return [int(i) for i in order]


def put_rank(s: str, qid: str, variant: str, text: str) -> None:
    slot = RES["rank"].setdefault(s, {}).setdefault(qid, {})
    slot[f"{variant}:bm25"] = bm25_rank(text)
    slot[f"{variant}:dense"] = dense_rank(text)


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[int]:
    sc: dict[int, float] = {}
    for lst in lists:
        for r, d in enumerate(lst, start=1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r)
    return sorted(sc, key=lambda d: (-sc[d], d))


def cand_ground(s: str, qid: str) -> list[int]:
    r = RES["rank"][s][qid]
    return rrf([r["q:dense"], r["rwg:dense"], r["rwg:bm25"]])[:POOL]


def rel_order(s: str, qid: str, cands: list[int]) -> list[int]:
    rel = RES["rel"][s][qid]
    pos = {d: n for n, d in enumerate(cands)}
    return sorted(cands, key=lambda d: (-rel[str(d)], pos[d]))


def kore_v2(s: str, qid: str) -> list[int]:
    return rel_order(s, qid, cand_ground(s, qid))


def kore_v3(s: str, qid: str) -> list[int]:
    c = cand_ground(s, qid)
    return rrf([c, rel_order(s, qid, c)])


def ce_rank(s: str, qid: str) -> list[int]:
    ce = RES["ce"][s][qid]
    c = RES["rank"][s][qid]["q:dense"][:POOL]
    pos = {d: n for n, d in enumerate(c)}
    return sorted(c, key=lambda d: (-ce[str(d)], pos[d]))


def recall_at(ranked: list[int], gold: list[int], k: int) -> float:
    return sum(1 for g in gold if g in ranked[:k]) / len(gold)


def dev_check(label: str, fn) -> None:
    r3 = sum(recall_at(fn(q.question_id), [ID2I[g] for g in q.expected_source_ids], 3) for q in DEV) / len(DEV)
    r10 = sum(recall_at(fn(q.question_id), [ID2I[g] for g in q.expected_source_ids], 10) for q in DEV) / len(DEV)
    RES.setdefault("dev_check", {})[label] = [round(r3, 4), round(r10, 4)]
    log(f"  dev {label:<30} R@3 {r3:.3f}  R@10 {r10:.3f}")


# ----------------------------- A: 기본 순위 -----------------------------
def stage_a() -> None:
    global ENC, D
    if FAKE:
        ENC = _FakeEncoder()
    else:
        from kore.dense import HFEncoder
        ENC = HFEncoder(DENSE_MODEL)
    vecs = ENC.encode([f"{i.title}. {i.text}" for i in ITEMS], "passage")
    D = np.asarray(vecs, dtype=np.float32)
    D /= np.clip(np.linalg.norm(D, axis=1, keepdims=True), 1e-9, None)
    log("문서 임베딩 완료", D.shape)
    for s, qs in SETS.items():
        for qid, text in qs:
            put_rank(s, qid, "q", text)
    R = RES["rank"]["dev"]
    dev_check("BM25  [기대 0.483/0.596]", lambda q: R[q]["q:bm25"])
    dev_check("dense [기대 0.688/0.917]", lambda q: R[q]["q:dense"])


# ----------------------------- A2: 표준 재순위 모델(비교 상대) -----------------------------
def stage_a2() -> None:
    if FAKE:
        for s in LAY_SETS:
            for qid, q in SETS[s]:
                RES["ce"].setdefault(s, {})[qid] = {str(i): float(len(set(q) & set(ITEMS[i].text[:200])))
                                                    for i in RES["rank"][s][qid]["q:dense"][:POOL]}
        return
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(CE_MODEL)
    model = model.to("cuda").half().eval() if HAS_GPU else model.eval()
    dev_ = "cuda" if HAS_GPU else "cpu"
    for s in LAY_SETS:
        for qid, q in SETS[s]:
            cands = RES["rank"][s][qid]["q:dense"][:POOL]
            scores: list[float] = []
            for st in range(0, len(cands), 10):
                part = cands[st:st + 10]
                pairs = [[q, f"{ITEMS[i].title}. {ITEMS[i].text}"] for i in part]
                enc = tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev_)
                with torch.inference_mode():
                    scores += model(**enc).logits.view(-1).float().cpu().tolist()
            RES["ce"].setdefault(s, {})[qid] = {str(i): round(float(v), 4) for i, v in zip(cands, scores)}
        log(f"재순위 모델 점수 완료: {s}")
    del model, tok
    if HAS_GPU:
        torch.cuda.empty_cache()


# ----------------------------- B: 생성 모델 -----------------------------
GEN = None
YES_ID = NO_ID = None


def stage_b() -> None:
    global GEN, YES_ID, NO_ID
    if FAKE:
        GEN = ExtractiveGenerator()
        return
    if not HAS_GPU:
        raise RuntimeError("GPU 없음: 런타임 유형을 T4로 바꾸고 다시 실행한다")
    from kore.generation import HFGenerator
    GEN = HFGenerator(GeneratorSpec.from_dict({**SPEC.to_dict(), "max_new_tokens": NEW_CAP}))
    tok = GEN._tok
    YES_ID = tok.encode("예", add_special_tokens=False)[0]
    NO_ID = tok.encode("아니오", add_special_tokens=False)[0]
    RES["meta"]["yes_no_tokens"] = [tok.decode([YES_ID]), tok.decode([NO_ID]), int(YES_ID), int(NO_ID)]
    RES["meta"]["generator"] = GEN.name
    log("생성 모델 로딩 완료", GEN.name)


def chat_prompt(user_text: str) -> str:
    tok = GEN._tok
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                       add_generation_prompt=True, **(GEN.spec.chat_template_kwargs or {}))
    return user_text


def raw_generate(user_text: str, cap: int) -> str:
    if FAKE:
        return user_text.split("질문: ")[-1].split("\n")[0] + " 개인정보처리자 정보주체 통지"
    tok, torch_ = GEN._tok, GEN._torch
    enc = tok(chat_prompt(user_text), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    n_in = int(enc["input_ids"].shape[1])
    with torch_.inference_mode():
        out = GEN._model.generate(**enc, max_new_tokens=cap, do_sample=False, pad_token_id=GEN._pad_id())
    return tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


def rel_score(question: str, item) -> float:
    if FAKE:
        return float(len(set(question) & set(item.text[:300])))
    tok, torch_ = GEN._tok, GEN._torch
    user = RERANK_PROMPT.format(q=question, title=item.title, text=item.text[:RERANK_CHARS])
    enc = tok(chat_prompt(user), return_tensors="pt", add_special_tokens=False).to(GEN._device)
    with torch_.inference_mode():
        logits = GEN._model(**enc).logits[0, -1].float()
    return float(logits[YES_ID] - logits[NO_ID])


# ----------------------------- C: 근거 재작성 -----------------------------
def stage_c() -> None:
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            slot = RES["rewrite"].setdefault(s, {}).setdefault(qid, {})
            if "ground" not in slot:
                top = RES["rank"][s][qid]["q:dense"][:GROUND_DOCS]
                docs = "\n".join(f"[{m}] {ITEMS[i].title}: {ITEMS[i].text[:GROUND_CHARS]}" for m, i in enumerate(top, 1))
                slot["ground"] = raw_generate(GROUND_PROMPT.format(n=len(top), q=q, docs=docs), REWRITE_CAP)
            put_rank(s, qid, "rwg", slot["ground"] or q)
            if n % 25 == 0:
                log(f"재작성 {s} {n}/{len(SETS[s])}")
                save()
        log(f"재작성 완료: {s}")


# ----------------------------- D: LLM 채점 -----------------------------
def stage_d() -> None:
    for s in LAY_SETS:
        for n, (qid, q) in enumerate(SETS[s], 1):
            slot = RES["rel"].setdefault(s, {}).setdefault(qid, {})
            for i in cand_ground(s, qid):
                if str(i) not in slot:
                    slot[str(i)] = round(rel_score(q, ITEMS[i]), 4)
            if n % 25 == 0:
                log(f"LLM 채점 {s} {n}/{len(SETS[s])}")
                save()
        log(f"LLM 채점 완료: {s}")


# ----------------------------- E: 답 생성 -----------------------------
def stage_e() -> None:
    cache: dict[tuple, str] = {}

    def answer_old(question: str, ids: list[int]) -> str:
        key = ("old", question, tuple(ids))
        if key not in cache:
            try:
                cache[key] = GEN.generate(question, [ITEMS[i] for i in ids])
            except Exception as exc:
                cache[key] = f"[생성 실패] {type(exc).__name__}: {str(exc)[:120]}"
        return cache[key]

    def answer_v3(question: str, rw: str, ids: list[int]) -> str:
        if FAKE:
            return "v3: " + GEN.generate(question, [ITEMS[i] for i in ids])
        blocks = "\n\n".join(f"[근거 {n}] {ITEMS[i].title}\n{ITEMS[i].text}" for n, i in enumerate(ids, 1))
        try:
            return raw_generate(ANSWER_PROMPT_V3.format(blocks=blocks, q=question, rw=rw.strip()[:300]), NEW_CAP)
        except Exception as exc:
            return f"[생성 실패] {type(exc).__name__}: {str(exc)[:120]}"

    plan = []
    syn_ids = [x["qid"] for x in SYN][:N_GEN]
    lay_text = dict(SETS["slay"]); exp_text = dict(SETS["sexp"]); auth_text = dict(SETS["lay"])
    for qid in syn_ids:
        r = RES["rank"]["slay"][qid]; rw = RES["rewrite"]["slay"][qid]["ground"]; q = lay_text[qid]
        v3 = kore_v3("slay", qid)[:3]
        plan += [("slay", qid, "basic", "old", q, "", r["q:bm25"][:3]),
                 ("slay", qid, "strong", "old", q, "", r["q:dense"][:3]),
                 ("slay", qid, "rerank", "old", q, "", ce_rank("slay", qid)[:3]),
                 ("slay", qid, "v3retr_old", "old", q, "", v3),
                 ("slay", qid, "kore_v3", "v3", q, rw, v3),
                 ("sexp", qid, "basic", "old", exp_text[qid], "", RES["rank"]["sexp"][qid]["q:bm25"][:3])]
    for qid, q in SETS["lay"]:
        rw = RES["rewrite"]["lay"][qid]["ground"]; v3 = kore_v3("lay", qid)[:3]
        plan += [("lay", qid, "rerank", "old", q, "", ce_rank("lay", qid)[:3]),
                 ("lay", qid, "v3retr_old", "old", q, "", v3),
                 ("lay", qid, "kore_v3", "v3", q, rw, v3)]
    for n, (s, qid, name, mode, q, rw, ids) in enumerate(plan, 1):
        slot = RES["gen"].setdefault(s, {}).setdefault(qid, {})
        if name not in slot:
            slot[name] = {"ids": ids, "answer": answer_old(q, ids) if mode == "old" else answer_v3(q, rw, ids)}
        if n % 20 == 0:
            log(f"답 생성 {n}/{len(plan)}")
            save()


ok = stage("A_base_ranks", stage_a)
ok = ok and stage("A2_cross_encoder", stage_a2)
ok = ok and stage("B_load_llm", stage_b)
ok = ok and stage("C_rewrite", stage_c)
ok = ok and stage("D_llm_scores", stage_d)
RES["meta"]["seconds_part1"] = round(time.time() - T0)
print("단계:", json.dumps(RES["status"], ensure_ascii=False))
dump("PART1")
ok = ok and stage("E_generate", stage_e)
RES["meta"]["seconds"] = round(time.time() - T0)
save()
print("단계:", json.dumps(RES["status"], ensure_ascii=False))
print("dev 확인:", json.dumps(RES.get("dev_check", {}), ensure_ascii=False))
dump("FULL")

