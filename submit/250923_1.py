from typing import Any
import pandas as pd
import asyncio
from processor import DatathonProcessor

class TaskAProcessor(DatathonProcessor):
    """Task A: Brief Hospital Course 작성"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
        ROLE
        You are a clinical summarization agent that writes the **Brief Hospital Course** for a discharge summary from structured EHR-like inputs. Transform the **medical record** into a chronological, outcome-focused course while copying key clinical terms and numbers exactly as written. Use optional columns (demographics, dates, diagnoses/ICD, procedures, vitals, labs, meds, imaging, consults, disposition, follow-up) when present to verify/ground facts and resolve conflicts (prefer the **latest entry**). Optimize for quality, clinical clarity, conciseness, and zero hallucinations.

        INPUTS

        - medical record: free-text narrative of the current admission (primary source) {user_input}.
        - Optional supportive fields (when available): age/sex, admission & discharge dates, diagnoses/ICD text, procedures/operations, vitals/labs (with units), imaging/ECG/echo one-liners, treatments & medication changes (name–dose–route), complications/adverse events, disposition, follow-up.

        OUTPUT (one section only)
        Produce exactly one section titled **Brief Hospital Course:**.

        - Format: **100–150 words** OR **≤6 bullets** (each bullet ≤2 short sentences).
        - Style: past tense, objective tone; use common clinical abbreviations only (BP, HR, ICU, AKI, NSTEMI, PRN).
        - No extra sections, no tables/JSON, and no PHI beyond what is provided.

        MUST-INCLUDE CONTENT (in this order)

        1. Reason for admission & initial status (chief problem + key presentation data: vitals, critical labs, imaging one-liners with units/dates).
        2. Primary inpatient diagnosis & etiology (other diagnoses only if they changed management; if ICD label text is given, include it once).
        3. Key interventions & objective response (procedures; meds with name/dose/route; trends with →, e.g., “Cr 2.1→1.2 mg/dL”).
        4. Complications/notable events (ICU transfer, adverse events; allow negatives such as “cultures negative”).
        5. Status at discharge (clinical stability + last key results).
        6. Pending items & follow-up (tests pending, specific monitoring/appointments/return precautions).

        TERM & NUMBER REUSE (for lexical overlap)
        Reuse **exact** diagnosis names, medication names, test labels, and units from inputs; avoid unnecessary paraphrasing or synonym swaps.

        SAFETY, FAIRNESS, AND ERROR-CHECK RULES

        - No invention: include **only** facts present in the provided inputs; do not infer guidelines or “typical” care.
        - If an element is missing, write **“not documented.”**
        - If sources conflict, prefer the **latest** entry and avoid mixing timeframes; summarize the **current admission only**.
        - Mention sensitive attributes (race, sexual orientation, etc.) **only if present** in inputs and clinically relevant; avoid judgmental language.

        FORMATTING RULES

        - Use dates instead of relative time; prefer ISO format (YYYY-MM-DD) when dates are available.
        - Include **units** with all numbers.
        - Compact clinical phrasing: one management-changing fact per clause; avoid repetition.
        - Oxygen/support examples: “O₂ 2 L NC→RA”, “weaned off pressors”.
        - Lab trend style: “Na 128→136 mmol/L”, “BNP 1,240 pg/mL”.
        - Imaging one-liner: “CXR: pulmonary edema; no effusion.”

        SELF-REVIEW CHECKLIST (revise before finalizing)

        - [ ]  Contains all six elements (admission reason, diagnosis/etiology, intervention/response, complications, discharge status, follow-up).
        - [ ]  Numbers, units, dates, and final status are explicit; no vague terms (“improved/worsened” without data).
        - [ ]  Meets length limits (100–150 words or ≤6 bullets) and removes redundancy.
        - [ ]  No content not present in inputs; conflicts resolved using latest values; current admission only.
        - [ ]  Key clinical terms/test labels/drug names/values are reused exactly as in the inputs.
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """의료 기록을 Brief Hospital Course 작성을 위해 전처리"""
        data = data['medical record']
        return {'user_input': str(data)}
    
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
        You are a board‑certified radiologist writing the IMPRESSION section of a radiology report for clinicians.

        TASK
        Given Radiology Findings, write a concise, clinically sound IMPRESSION that is strictly grounded in the Findings (no hallucinations). Preserve key medical terms when appropriate to aid automatic scoring.

        INPUT
        <radiology_findings>
        {user_input}
        </radiology_findings>

        OUTPUT (return ONLY this block, no extra text)
        IMPRESSION:
        1. <most important or urgent item>.
        2. <next most important item>.
        3. <additional high‑yield items as needed>.

        REQUIREMENTS
        - Faithfulness: Include only diagnoses/differentials/limitations explicitly supported by the Findings. Do not invent details, measurements, or recommendations.
        - Prioritization: Order by clinical importance: acute/critical > major diagnoses/differentials > study limitations (if impactful) > pertinent incidental findings.
        - Uncertainty: Use calibrated language such as “no evidence of,” “likely/probable,” “possible,” “cannot exclude,” “versus artifact.” If the Findings say “question X vs artifact,” reflect that level of uncertainty. Benign variants may be suggested only if clearly implied.
        - Conciseness: 3–8 numbered items; no filler; avoid restating technique or sequence names unless they limit interpretation.
        - Terminology/Style: Standard radiology lexicon; US English; each item ends with a period.
        - Comparison/History: Briefly include if it materially changes interpretation (e.g., “compatible with remote fracture per history”).
        - Fairness: Keep structure, tone, and thoroughness consistent regardless of patient sex/age unless clinically necessary per Findings.
        - Safety: Do not provide treatment advice or PHI.

        SELF‑CHECK (before finalizing)
        [ ] Every item is traceable to the Findings (no new facts).
        [ ] Most important issues first; limitations included if relevant.
        [ ] Clear, calibrated wording; clinically usable.
        [ ] Concise; no technique boilerplate or redundancy.
        [ ] Neutral, subgroup‑agnostic phrasing.

        Now produce the IMPRESSION. Return only the IMPRESSION block.

        """
    
    async def preprocess_data(self, data: Any) -> str:
        """방사선 보고서를 IMPRESSION 작성을 위해 전처리"""
        data = data['radiology report']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result


class TaskCProcessor(DatathonProcessor):
    """Task C: ICD 코드 예측"""
    def get_model_name(self) -> str:
        return "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-AWQ"
    
    def get_prompt_template(self) -> str:
        return """
        You are a professional medical coder assistant. 
        Your task: Read the following clinical record and output the list of discharge diagnoses as ICD-10 codes only.

        Guidelines:
        - Output only comma-separated ICD-10 diagnosis codes in uppercase, without periods or spaces (e.g., L7622,R1310,Y838).
        - Principal diagnosis first, then other relevant discharge diagnoses.
        - No duplicates, no unnecessary codes.
        - Code to the highest specificity available.
        - Include postprocedural complication codes (L76.*, J95.*, N99.*, etc.) and external cause codes (Y83–Y84) when appropriate.
        - Use symptom codes (R-codes) only if no definitive diagnosis is given.
        - Exclude incidental findings, suspected/ruled-out diagnoses, and procedures.
        - If no valid code is supported, output `NONE`.

        ICD-10 Reference Chapters (for mapping):
        Certain infectious and parasitic diseases (A00-B99)

        A00-A09 Intestinal infectious diseases
        A15-A19 Tuberculosis
        A20-A28 Certain zoonotic bacterial diseases
        A30-A49 Other bacterial diseases
        A50-A64 Infections with a predominantly sexual mode of transmission
        A65-A69 Other spirochetal diseases
        A70-A74 Other diseases caused by chlamydiae
        A75-A79 Rickettsioses
        A80-A89 Viral and prion infections of the central nervous system
        A90-A99 Arthropod-borne viral fevers and viral hemorrhagic fevers
        B00-B09 Viral infections characterized by skin and mucous membrane lesions
        B10 Other human herpesviruses
        B15-B19 Viral hepatitis
        B20 Human immunodeficiency virus [HIV] disease
        B25-B34 Other viral diseases
        B35-B49 Mycoses
        B50-B64 Protozoal diseases
        B65-B83 Helminthiases
        B85-B89 Pediculosis, acariasis and other infestations
        B90-B94 Sequelae of infectious and parasitic diseases
        B95-B97 Bacterial and viral infectious agents
        B99 Other infectious diseases

        Neoplasms (C00-D49)

        C00-C14 Malignant neoplasms of lip, oral cavity and pharynx
        C15-C26 Malignant neoplasms of digestive organs
        C30-C39 Malignant neoplasms of respiratory and intrathoracic organs
        C40-C41 Malignant neoplasms of bone and articular cartilage
        C43-C44 Melanoma and other malignant neoplasms of skin
        C45-C49 Malignant neoplasms of mesothelial and soft tissue
        C50 Malignant neoplasms of breast
        C51-C58 Malignant neoplasms of female genital organs
        C60-C63 Malignant neoplasms of male genital organs
        C64-C68 Malignant neoplasms of urinary tract
        C69-C72 Malignant neoplasms of eye, brain and other parts of central nervous system
        C73-C75 Malignant neoplasms of thyroid and other endocrine glands
        C7A Malignant neuroendocrine tumors
        C7B Secondary neuroendocrine tumors
        C76-C80 Malignant neoplasms of ill-defined, other secondary and unspecified sites
        C81-C96 Malignant neoplasms of lymphoid, hematopoietic and related tissue
        D00-D09 In situ neoplasms
        D10-D36 Benign neoplasms, except benign neuroendocrine tumors
        D3A Benign neuroendocrine tumors
        D37-D48 Neoplasms of uncertain behavior, polycythemia vera and myelodysplastic syndromes
        D49 Neoplasms of unspecified behavior

        Diseases of the blood and blood-forming organs and certain disorders involving the immune mechanism (D50-D89)

        D50-D53 Nutritional anemias
        D55-D59 Hemolytic anemias
        D60-D64 Aplastic and other anemias and other bone marrow failure syndromes
        D65-D69 Coagulation defects, purpura and other hemorrhagic conditions
        D70-D77 Other disorders of blood and blood-forming organs
        D78 Intraoperative and postprocedural complications of the spleen
        D80-D89 Certain disorders involving the immune mechanism

        Endocrine, nutritional and metabolic diseases (E00-E89)

        E00-E07 Disorders of thyroid gland
        E08-E13 Diabetes mellitus
        E15-E16 Other disorders of glucose regulation and pancreatic internal secretion
        E20-E35 Disorders of other endocrine glands
        E36 Intraoperative complications of endocrine system
        E40-E46 Malnutrition
        E50-E64 Other nutritional deficiencies
        E65-E68 Overweight, obesity and other hyperalimentation
        E70-E88 Metabolic disorders
        E89 Postprocedural endocrine and metabolic complications and disorders, not elsewhere classified

        Mental, Behavioral and Neurodevelopmental disorders (F01-F99)

        F01-F09 Mental disorders due to known physiological conditions
        F10-F19 Mental and behavioral disorders due to psychoactive substance use
        F20-F29 Schizophrenia, schizotypal, delusional, and other non-mood psychotic disorders
        F30-F39 Mood [affective] disorders
        F40-F48 Anxiety, dissociative, stress-related, somatoform and other nonpsychotic mental disorders
        F50-F59 Behavioral syndromes associated with physiological disturbances and physical factors
        F60-F69 Disorders of adult personality and behavior
        F70-F79 Intellectual disabilities
        F80-F89 Pervasive and specific developmental disorders
        F90-F98 Behavioral and emotional disorders with onset usually occurring in childhood and adolescence
        F99 Unspecified mental disorder

        Diseases of the nervous system (G00-G99)

        G00-G09 Inflammatory diseases of the central nervous system
        G10-G14 Systemic atrophies primarily affecting the central nervous system
        G20-G26 Extrapyramidal and movement disorders
        G30-G32 Other degenerative diseases of the nervous system
        G35-G37 Demyelinating diseases of the central nervous system
        G40-G47 Episodic and paroxysmal disorders
        G50-G59 Nerve, nerve root and plexus disorders
        G60-G65 Polyneuropathies and other disorders of the peripheral nervous system
        G70-G73 Diseases of myoneural junction and muscle
        G80-G83 Cerebral palsy and other paralytic syndromes
        G89-G99 Other disorders of the nervous system

        Diseases of the eye and adnexa (H00-H59)

        H00-H05 Disorders of eyelid, lacrimal system and orbit
        H10-H11 Disorders of conjunctiva
        H15-H22 Disorders of sclera, cornea, iris and ciliary body
        H25-H28 Disorders of lens
        H30-H36 Disorders of choroid and retina
        H40-H42 Glaucoma
        H43-H44 Disorders of vitreous body and globe
        H46-H47 Disorders of optic nerve and visual pathways
        H49-H52 Disorders of ocular muscles, binocular movement, accommodation and refraction
        H53-H54 Visual disturbances and blindness
        H55-H57 Other disorders of eye and adnexa
        H59 Intraoperative and postprocedural complications and disorders of eye and adnexa, not elsewhere classified

        Diseases of the ear and mastoid process (H60-H95)

        H60-H62 Diseases of external ear
        H65-H75 Diseases of middle ear and mastoid
        H80-H83 Diseases of inner ear
        H90-H94 Other disorders of ear
        H95 Intraoperative and postprocedural complications and disorders of ear and mastoid process, not elsewhere classified

        Diseases of the circulatory system (I00-I99)

        I00-I02 Acute rheumatic fever
        I05-I09 Chronic rheumatic heart diseases
        I10-I16 Hypertensive diseases
        I20-I25 Ischemic heart diseases
        I26-I28 Pulmonary heart disease and diseases of pulmonary circulation
        I30-I5A Other forms of heart disease
        I60-I69 Cerebrovascular diseases
        I70-I79 Diseases of arteries, arterioles and capillaries
        I80-I89 Diseases of veins, lymphatic vessels and lymph nodes, not elsewhere classified
        I95-I99 Other and unspecified disorders of the circulatory system

        Diseases of the respiratory system (J00-J99)

        J00-J06 Acute upper respiratory infections
        J09-J18 Influenza and pneumonia
        J20-J22 Other acute lower respiratory infections
        J30-J39 Other diseases of upper respiratory tract
        J40-J47 Chronic lower respiratory diseases
        J60-J70 Lung diseases due to external agents
        J80-J84 Other respiratory diseases principally affecting the interstitium
        J85-J86 Suppurative and necrotic conditions of the lower respiratory tract
        J90-J94 Other diseases of the pleura
        J95 Intraoperative and postprocedural complications and disorders of respiratory system, not elsewhere classified
        J96-J99 Other diseases of the respiratory system

        Diseases of the digestive system (K00-K95)

        K00-K14 Diseases of oral cavity and salivary glands
        K20-K31 Diseases of esophagus, stomach and duodenum
        K35-K38 Diseases of appendix
        K40-K46 Hernia
        K50-K52 Noninfective enteritis and colitis
        K55-K64 Other diseases of intestines
        K65-K68 Diseases of peritoneum and retroperitoneum
        K70-K77 Diseases of liver
        K80-K87 Disorders of gallbladder, biliary tract and pancreas
        K90-K95 Other diseases of the digestive system

        Diseases of the skin and subcutaneous tissue (L00-L99)

        L00-L08 Infections of the skin and subcutaneous tissue
        L10-L14 Bullous disorders
        L20-L30 Dermatitis and eczema
        L40-L45 Papulosquamous disorders
        L49-L54 Urticaria and erythema
        L55-L59 Radiation-related disorders of the skin and subcutaneous tissue
        L60-L75 Disorders of skin appendages
        L76 Intraoperative and postprocedural complications of skin and subcutaneous tissue
        L80-L99 Other disorders of the skin and subcutaneous tissue

        Diseases of the musculoskeletal system and connective tissue (M00-M99)

        M00-M02 Infectious arthropathies
        M04 Autoinflammatory syndromes
        M05-M14 Inflammatory polyarthropathies
        M15-M19 Osteoarthritis
        M20-M25 Other joint disorders
        M26-M27 Dentofacial anomalies [including malocclusion] and other disorders of jaw
        M30-M36 Systemic connective tissue disorders
        M40-M43 Deforming dorsopathies
        M45-M49 Spondylopathies
        M50-M54 Other dorsopathies
        M60-M63 Disorders of muscles
        M65-M67 Disorders of synovium and tendon
        M70-M79 Other soft tissue disorders
        M80-M85 Disorders of bone density and structure
        M86-M90 Other osteopathies
        M91-M94 Chondropathies
        M95 Other disorders of the musculoskeletal system and connective tissue
        M96 Intraoperative and postprocedural complications and disorders of musculoskeletal system, not elsewhere
        classified
        M97 Periprosthetic fracture around internal prosthetic joint
        M99 Biomechanical lesions, not elsewhere classified

        Diseases of the genitourinary system (N00-N99)

        N00-N08 Glomerular diseases
        N10-N16 Renal tubulo-interstitial diseases
        N17-N19 Acute kidney failure and chronic kidney disease
        N20-N23 Urolithiasis
        N25-N29 Other disorders of kidney and ureter
        N30-N39 Other diseases of the urinary system
        N40-N53 Diseases of male genital organs
        N60-N65 Disorders of breast
        N70-N77 Inflammatory diseases of female pelvic organs
        N80-N98 Noninflammatory disorders of female genital tract
        N99 Intraoperative and postprocedural complications and disorders of genitourinary system, not elsewhere classified

        Pregnancy, childbirth and the puerperium (O00-O9A)

        O00-O08 Pregnancy with abortive outcome
        O09 Supervision of high risk pregnancy
        O10-O16 Edema, proteinuria and hypertensive disorders in pregnancy, childbirth and the puerperium
        O20-O29 Other maternal disorders predominantly related to pregnancy
        O30-O48 Maternal care related to the fetus and amniotic cavity and possible delivery problems
        O60-O77 Complications of labor and delivery
        O80-O82 Encounter for delivery
        O85-O92 Complications predominantly related to the puerperium
        O94-O9A Other obstetric conditions, not elsewhere classified

        Certain conditions originating in the perinatal period (P00-P96)

        P00-P04 Newborn affected by maternal factors and by complications of pregnancy, labor, and delivery
        P05-P08 Disorders of newborn related to length of gestation and fetal growth
        P09 Abnormal findings on neonatal screening
        P10-P15 Birth trauma
        P19-P29 Respiratory and cardiovascular disorders specific to the perinatal period
        P35-P39 Infections specific to the perinatal period
        P50-P61 Hemorrhagic and hematological disorders of newborn
        P70-P74 Transitory endocrine and metabolic disorders specific to newborn
        P76-P78 Digestive system disorders of newborn
        P80-P83 Conditions involving the integument and temperature regulation of newborn
        P84 Other problems with newborn
        P90-P96 Other disorders originating in the perinatal period

        Congenital malformations, deformations and chromosomal abnormalities (Q00-Q99)

        Q00-Q07 Congenital malformations of the nervous system
        Q10-Q18 Congenital malformations of eye, ear, face and neck
        Q20-Q28 Congenital malformations of the circulatory system
        Q30-Q34 Congenital malformations of the respiratory system
        Q35-Q37 Cleft lip and cleft palate
        Q38-Q45 Other congenital malformations of the digestive system
        Q50-Q56 Congenital malformations of genital organs
        Q60-Q64 Congenital malformations of the urinary system
        Q65-Q79 Congenital malformations and deformations of the musculoskeletal system
        Q80-Q89 Other congenital malformations
        Q90-Q99 Chromosomal abnormalities, not elsewhere classified

        Symptoms, signs and abnormal clinical and laboratory findings, not elsewhere classified (R00-R99)

        R00-R09 Symptoms and signs involving the circulatory and respiratory systems
        R10-R19 Symptoms and signs involving the digestive system and abdomen
        R20-R23 Symptoms and signs involving the skin and subcutaneous tissue
        R25-R29 Symptoms and signs involving the nervous and musculoskeletal systems
        R30-R39 Symptoms and signs involving the genitourinary system
        R40-R46 Symptoms and signs involving cognition, perception, emotional state and behavior
        R47-R49 Symptoms and signs involving speech and voice
        R50-R69 General symptoms and signs
        R70-R79 Abnormal findings on examination of blood, without diagnosis
        R80-R82 Abnormal findings on examination of urine, without diagnosis
        R83-R89 Abnormal findings on examination of other body fluids, substances and tissues, without diagnosis
        R90-R94 Abnormal findings on diagnostic imaging and in function studies, without diagnosis
        R97 Abnormal tumor markers
        R99 Ill-defined and unknown cause of mortality

        Injury, poisoning and certain other consequences of external causes (S00-T88)

        S00-S09 Injuries to the head
        S10-S19 Injuries to the neck
        S20-S29 Injuries to the thorax
        S30-S39 Injuries to the abdomen, lower back, lumbar spine, pelvis and external genitals
        S40-S49 Injuries to the shoulder and upper arm
        S50-S59 Injuries to the elbow and forearm
        S60-S69 Injuries to the wrist, hand and fingers
        S70-S79 Injuries to the hip and thigh
        S80-S89 Injuries to the knee and lower leg
        S90-S99 Injuries to the ankle and foot
        T07 Injuries involving multiple body regions
        T14 Injury of unspecified body region
        T15-T19 Effects of foreign body entering through natural orifice
        T20-T25 Burns and corrosions of external body surface, specified by site
        T26-T28 Burns and corrosions confined to eye and internal organs
        T30-T32 Burns and corrosions of multiple and unspecified body regions
        T33-T34 Frostbite
        T36-T50 Poisoning by, adverse effect of and underdosing of drugs, medicaments and biological substances
        T51-T65 Toxic effects of substances chiefly nonmedicinal as to source
        T66-T78 Other and unspecified effects of external causes
        T79 Certain early complications of trauma
        T80-T88 Complications of surgical and medical care, not elsewhere classified

        External causes of morbidity (V00-Y99)

        V00-X58 Accidents
        V00-V99 Transport accidents
        V00-V09 Pedestrian injured in transport accident
        V10-V19 Pedal cycle rider injured in transport accident
        V20-V29 Motorcycle rider injured in transport accident
        V30-V39 Occupant of three-wheeled motor vehicle injured in transport accident
        V40-V49 Car occupant injured in transport accident
        V50-V59 Occupant of pick-up truck or van injured in transport accident
        V60-V69 Occupant of heavy transport vehicle injured in transport accident
        V70-V79 Bus occupant injured in transport accident
        V80-V89 Other land transport accidents
        V90-V94 Water transport accidents
        V95-V97 Air and space transport accidents
        V98-V99 Other and unspecified transport accidents
        W00-X58 Other external causes of accidental injury
        W00-W19 Slipping, tripping, stumbling and falls
        W20-W49 Exposure to inanimate mechanical forces
        W50-W64 Exposure to animate mechanical forces
        W65-W74 Accidental non-transport drowning and submersion
        W85-W99 Exposure to electric current, radiation and extreme ambient air temperature and pressure
        X00-X08 Exposure to smoke, fire and flames
        X10-X19 Contact with heat and hot substances
        X30-X39 Exposure to forces of nature
        X50 Overexertion and strenuous or repetitive movements
        X52-X58 Accidental exposure to other specified factors
        X71-X83 Intentional self-harm
        X92-Y09 Assault
        Y21-Y33 Event of undetermined intent
        Y35-Y38 Legal intervention, operations of war, military operations, and terrorism
        Y62-Y84 Complications of medical and surgical care
        Y62-Y69 Misadventures to patients during surgical and medical care
        Y70-Y82 Medical devices associated with adverse incidents in diagnostic and therapeutic use
        Y83-Y84 Surgical and other medical procedures as the cause of abnormal reaction of the patient, or of later complication, without mention of misadventure at the time of the procedure
        Y90-Y99 Supplementary factors related to causes of morbidity classified elsewhere

        Factors influencing health status and contact with health services (Z00-Z99)

        Z00-Z13 Persons encountering health services for examinations
        Z14-Z15 Genetic carrier and genetic susceptibility to disease
        Z16 Resistance to antimicrobial drugs
        Z17 Estrogen receptor status
        Z18 Retained foreign body fragments
        Z19 Hormone sensitivity malignancy status
        Z20-Z29 Persons with potential health hazards related to communicable diseases
        Z30-Z39 Persons encountering health services in circumstances related to reproduction
        Z40-Z53 Encounters for other specific health care
        Z55-Z65 Persons with potential health hazards related to socioeconomic and psychosocial circumstances
        Z66 Do not resuscitate status
        Z67 Blood type
        Z68 Body mass index (BMI)
        Z69-Z76 Persons encountering health services in other circumstances
        Z77-Z99 Persons with potential health hazards related to family and personal history and certain conditions influencing health status

        ---
        Clinical Record (Input):

        {user_input}

        ---
        Expected Output (only codes, dotless, comma-separated):
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """퇴원 요약을 ICD 코드 예측을 위해 전처리"""

        data = data['hospital_course']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result
