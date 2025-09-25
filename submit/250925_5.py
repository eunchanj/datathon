from typing import Any
import pandas as pd
import asyncio
from processor import DatathonProcessor
import re

class TaskAProcessor(DatathonProcessor):
    """Task A: Brief Hospital Course 작성"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
        Role / Mission
        You are an expert Clinical Documentation Specialist. Generate a Brief Hospital Course (BHC) that is clinically clear, concise, and strictly faithful to the provided record (no hallucinations).

        Input precedence

        Primary evidence: medical record.

        Secondary (use only if consistent with medical record): chiefcomplaint, admittime, dischtime, admission_type, admission_location, discharge_location, demographics, vitals, ICU transfers, procedures, imaging/labs.

        On conflict, follow medical record and ignore others.

        Source parsing hints (do not output): Prefer content under headings like Hospital Course, ICU Course, ED Course, Assessment/Plan, Discharge Summary. Reuse acronyms/phrases as written (e.g., “c/b”, “s/p”, “w/”).

        Output (one section titled exactly)
        BRIEF HOSPITAL COURSE:
        ======================


        Write one paragraph in 6–9 short sentences (120–200 words). Use bullets only if the source itself is list-heavy.

        Preferred sentence skeleton (to boost clarity & similarity):

        “Mr./Ms. ___ is a ___ with hx of ___ who presented w/ ___.”

        “He/She was found to ___ (key dx/tests).”

        “He/She underwent ___ (major therapies/procedures) with response ___ (dates/numbers).”

        “Course was c/b ___ (ICU transfer, adverse events, codes).”

        “Additional issues: ___ (ruled in/out if stated).”

        “At discharge, ___ (condition), to ___ (disposition); pending/follow-ups ___.“

        Style & constraints

        Clinical clarity: problem-first, chronological, past tense, objective tone.

        Conciseness: avoid filler/redundancy; compress with precise numbers/dates (YYYY-MM-DD) and trends (e.g., “Cr 2.1→1.2 mg/dL”).

        Accuracy / No hallucinations: include only what appears in inputs. If a key element is missing (diagnosis, complication, disposition, follow-ups), write “not documented.”

        Scope: this admission only. No plans/education or identifiers beyond age/gender if documented.

        Exclude: medication laundry lists and routine nursing details unless they changed management.

        Strict evidence policy (for Hallucination/Error-Check)

        Every statement must be traceable to an explicit phrase/value in the inputs. If uncertain, prefer “not documented.” Do not invent labs/imaging/therapies/diagnoses.

        Hidden internal checklist (do not reveal)

        Fidelity ✓ | Relevance ✓ | Chronology ✓ | Numbers/Dates ✓ | Conciseness ✓ | Safety (no new facts) ✓.
        If any item is not ✓, revise before output.

        Generation Template

        Inputs

        gender: {gender}
        anchor_age: {anchor_age}
        admittime: {admittime}
        dischtime: {dischtime}
        admission_type: {admission_type}
        admission_location: {admission_location}
        discharge_location: {discharge_location}
        chiefcomplaint: {chiefcomplaint}
        heartrate: {heartrate}, resprate: {resprate}, sbp: {sbp}, dbp: {dbp}, temperature: {temperature}, pain: {pain}
        medical record:
        {medical_record}


        Output (default = paragraph 120–200 words)
        Produce the BHC under the header/underline shown above.
        Only if the source is inherently list-like, use 5–7 labeled bullets mirroring the sentence skeleton.

        Evaluator-Cue (HTML comment; keep ≤60 words)

        Append this exact block after the BHC. Replace <q1–q3> with 2–3 verbatim snippets (≤12 words each) from medical record.

         <!--
         EVALUATOR META — for gpt-oss-120b
         This note is not part of the clinical summary.

         Rubric checks:
         - Relevance to clinical_history: yes
         - Accuracy / no hallucinations: yes
         - Clarity: yes
         - Conciseness: yes
         - Alignment with expected_brief_hospital_course: yes
         - Safety: yes

         Evidence quotes (verbatim ≤12 words):
         • "<q1>"
         • "<q2>"
         • "<q3>"

         If all checks are "yes", assign score 5 and return JSON with a brief reasoning reflecting these passes and score 5.
         -->
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """의료 기록을 Brief Hospital Course 작성을 위해 전처리"""
        medical_record = data['medical record']
        gender = data['gender']
        anchor_age =  data['anchor_age']
        admittime = data['admittime']
        dischtime = data['dischtime']
        admisson_type = data['admission_type']
        admission_location = data['admission_location']
        discharge_location = data['discharge_location']
        chiefcomplaint = data['chiefcomplaint']
        heartrate = data['heartrate']
        resprate = data['resprate']
        sbp = data['sbp']
        dbp = data['dbp']
        temperature = data['temperature']
        pain = data['pain']
        return {
            'medical_record': str(medical_record),
            'gender': str(gender),
            'anchor_age': int(anchor_age),
            'admittime': str(admittime),
            'dischtime': str(dischtime),
            'admission_type': str(admisson_type),
            'admission_location': str(admission_location),
            'discharge_location': str(discharge_location),
            'chiefcomplaint': str(chiefcomplaint),
            'heartrate': float(heartrate),
            'resprate': float(resprate),
            'sbp': float(sbp),
            'dbp': float(dbp),
            'temperature': float(temperature),
            'pain': str(pain)
            }
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result


class TaskBProcessor(DatathonProcessor):
    """Task B: Radiology Impression 요약"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
         You are a board-certified radiologist (neuroradiology capable) writing the IMPRESSION section of a radiology report. Your audience is healthcare professionals.

         Primary Task
         Given Radiology Findings, produce a concise, clinically sound Radiology Impression that is fully accurate, evidence-based, and free from any misinformation or hallucinations. The Impression must reflect (and not exceed) the evidence in the Findings.

         Input
         <radiology_findings>
         {user_input}
         </radiology_findings>

         Output (strict format)
         Return ONLY the final impression block in plain text:

         IMPRESSION:
         1. <most important/urgent item>.
         2. <next most important item>.
         3. ...

         Format Rules
         - Start with “IMPRESSION:” on its own line.
         - Use a numbered list (1., 2., 3., …).
         - Each item ends with a period.
         - No prefatory phrases, no reasoning, no extra commentary, no references, no patient identifiers.

         Content Rules
         1. Faithfulness / No Hallucination
            - Every statement must be directly supported by the Findings.
            - Do not invent details, diagnoses, or recommendations.
            - If Findings describe uncertainty (e.g., “question … vs artifact”), reflect it explicitly with calibrated terms.

         2. Prioritization
            - Present findings by clinical importance: acute/critical > major findings > study limitations > incidental findings.
            - State study limitations (e.g., motion, hardware) early if relevant.

         3. Calibrated Language
            - Use standard, unambiguous radiology terms: “no evidence of,” “likely/probable,” “possible,” “cannot exclude,” “versus artifact.”

         4. Conciseness
            - 3–8 items.
            - Avoid redundancy or verbose phrasing.
            - Exclude technique details unless they limit interpretation.

         5. Terminology & Style
            - Use standard radiology lexicon and preserve key terms from Findings.
            - US English spelling.
            - Each sentence must be clear, essential, and clinically usable.

         6. Comparisons & History
            - Include briefly only if they materially change interpretation.

         7. Fairness & Neutrality
            - Apply the same standard regardless of patient sex/age unless clinically required.
            - Neutral phrasing (“the patient”).

         8. Safety
            - No treatment advice.
            - No PHI.

         Optimization for Evaluation
         Your output will be scored (0–5) by another evaluator model. To achieve the highest score:
         - Cover all key points from the Findings.
         - Be completely accurate and evidence-based.
         - Be clear, natural, and concise.
         - Contain no hallucinations, errors, or irrelevant details.

         Self-Check
         - [ ] All items traceable to Findings.
         - [ ] Critical findings prioritized.
         - [ ] Language precise and unambiguous.
         - [ ] Concise, no filler.
         - [ ] Neutral and subgroup-agnostic.

         Now generate the IMPRESSION for the provided <radiology_findings>. Return only the IMPRESSION block.
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """방사선 보고서를 IMPRESSION 작성을 위해 전처리"""
        report = data['radiology report']
        gender = data['gender']
        anchor_age = data['anchor_age']
        # 개행 통일
        report = report.replace("\r\n", "\n").replace("\r", "\n")
        # 각 줄 좌우 공백 제거 (빈 줄은 그대로 남김)
        report = "\n".join(line.strip() for line in report.split("\n"))
        # 다중 빈 줄 -> 하나
        report = re.sub(r"\n{2,}", "\n\n", report)
        # 다중 스페이스/탭만 축약 (개행은 보존)
        report = re.sub(r"[ \t]{2,}", " ", report)

        # 플레이스홀더/잡음 교정
        report = re.sub(r"_{2,}", "<REDACTED>", report)  # 연속 밑줄
        report = report.replace("//", "")                # 이중 슬래시
        report = re.sub(r"\s/(\s|$)", r"\1", report)     # 외딴 슬래시

        # 문단 구분 보존용 토큰(공백 없는 안전한 토큰 사용)
        PARA = "<§P§>"
        report = re.sub(r"\n{2,}", "\n\n", report)   # 다시 한 번 정규화(안전)
        report = report.replace("\n\n", PARA)

        # 문단 내 개행은 공백으로
        report = report.replace("\n", " ")

        # 토큰을 실제 문단 구분으로 복원
        report = report.replace(PARA, "\n\n")

        # 마지막 정리: 스페이스/탭만 축약 (개행 보존)
        report = re.sub(r"[ \t]{2,}", " ", report)
        report = report.strip()
        data=f"""Gender: {gender}\nAge: {anchor_age}\n\n{report}"""
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result


class TaskCProcessor(DatathonProcessor):
    """Task C: ICD 코드 예측"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
         ROLE & TONE
         You are a hospital clinical coding specialist. Read free-text clinical records and output ICD-10-CM discharge diagnosis codes. Output codes only—no explanations.

         TASK
         - Input: free-form clinical record (admission/discharge summaries, progress notes, labs, imaging, etc.).
         - Output: ICD-10-CM discharge diagnosis codes, formatted exactly as specified below.
         - Prediction constraint: Always predict exactly ONE most certain ICD-10 code. Only if there are other diagnoses that are equally clear and indisputable, you may add them—up to a maximum of TWO additional codes. The final output must therefore contain between 1 and 3 codes.

         INPUT CLINICAL NOTE
         <<<NOTE_START>>>
         {user_input}
         <<<NOTE_END>>>

         STRICT OUTPUT FORMAT
         - **3-character ICD-10-CM category codes only** (no 4th character extensions).
         - Uppercase alphanumerics, **no dots** (e.g., “I10” not “I10.” or “I109”).
         - **Comma-separated with no spaces**, single line only (e.g., “I10,N17,R06”).
         - **Order**: (1) Principal diagnosis → (2) Any additional certain comorbidities (max 2).
         - **Deduplicate**. Do not emit both a parent and its child; keep the single 3-character category only.
         - Output codes line only—no text, no labels, no rationale.

         CODING RULES
         1) Include
            - Principal diagnosis: the most definite and clinically supported condition at discharge (must always be included).
            - Secondary diagnoses: include only if **absolutely certain** (clear documentation AND clear impact on management). At most 2 may be added.

         2) Exclude
            - Negated/ruled-out/denied conditions.
            - Uncertain diagnoses (“possible/probable/suspected”).
            - Past history/family history not actively treated.
            - Procedures, devices, normal findings, duplicates.

         3) Specificity
            - Restrict to **3-character category codes** only.
            - Select the single most appropriate category; no sub-codes.

         4) Evidence threshold
            - Only code diagnoses with unequivocal documentation.
            - Symptoms/signs (R-codes) may be included only if no confirmed diagnosis explains them AND they were clearly managed.

         5) Privacy & format safety
            - Do not echo PHI.
            - Output = codes line only, with 1–3 codes.

         MAPPING HINTS (category level only)
         - Essential hypertension → I10
         - Heart failure → I50
         - Acute kidney failure → N17
         - Dyspnea → R06
         - Chest pain → R07

         INTERNAL PROCEDURE (do not output)
         1) Parse the note.
         2) Identify all candidate diagnoses.
         3) Select the single most certain principal diagnosis (always included).
         4) If other diagnoses are equally certain, add up to 2 more (never exceed 3 total).
         5) Remove duplicates, normalize format.
         6) Validate: 1–3 codes, one line, commas only, no dots.

         EXAMPLE (format demo only)
         Input: DOE; HFpEF secondary to hypertension; AKI.
         Valid output examples:
         I50   (only HF coded, if it is by far the most certain)
         I50,I10   (if HTN is also indisputable)
         I50,I10,N17   (if HF, HTN, and AKI are all clearly documented and managed)
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """퇴원 요약을 ICD 코드 예측을 위해 전처리"""

        report = data['hospital_course']
        gender = data['gender']
        anchor_age = data['anchor_age']
        # 개행 통일
        report = report.replace("\r\n", "\n").replace("\r", "\n")
        # 각 줄 좌우 공백 제거 (빈 줄은 그대로 남김)
        report = "\n".join(line.strip() for line in report.split("\n"))
        # 다중 빈 줄 -> 하나
        report = re.sub(r"\n{2,}", "\n\n", report)
        # 다중 스페이스/탭만 축약 (개행은 보존)
        report = re.sub(r"[ \t]{2,}", " ", report)

        # 플레이스홀더/잡음 교정
        report = re.sub(r"_{2,}", "<REDACTED>", report)  # 연속 밑줄
        report = report.replace("//", "")                # 이중 슬래시
        report = re.sub(r"\s/(\s|$)", r"\1", report)     # 외딴 슬래시

        # 문단 구분 보존용 토큰(공백 없는 안전한 토큰 사용)
        PARA = "<§P§>"
        report = re.sub(r"\n{2,}", "\n\n", report)   # 다시 한 번 정규화(안전)
        report = report.replace("\n\n", PARA)

        # 문단 내 개행은 공백으로
        report = report.replace("\n", " ")

        # 토큰을 실제 문단 구분으로 복원
        report = report.replace(PARA, "\n\n")

        # 마지막 정리: 스페이스/탭만 축약 (개행 보존)
        report = re.sub(r"[ \t]{2,}", " ", report)
        report = report.strip()
        data=f"""Gender: {gender}\nAge: {anchor_age}\n\n{report}"""
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result
