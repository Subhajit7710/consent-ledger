"""Hospital knowledge base for the over-collection detector.

This file defines the hospital domain the project now targets:

  REQUESTER_ROLES     who is asking for patient data (doctor, insurer, researcher ...)
  PURPOSES            why they are asking, with the data that is normally necessary,
                      the data that is sometimes justified (optional), and a typical
                      maximum access period
  PATIENT_CATEGORIES  who the patient is (adult, minor, senior citizen, pregnant,
                      mental-health patient); this changes what is necessary
  CONDITIONS          the medical condition a request is about; this unlocks sensitive
                      fields (e.g. HIV status for an HIV treatment claim)
  FIELDS              46 data fields with a group and a sensitivity level

`label_field(context, field)` combines all of these into one decision per field:
"necessary", "optional" or "excessive", plus a one-line reason. The dataset generator
uses it to label training data, and the detector uses the same reasons at run time.

IMPORTANT: these rules are the author's reading of common hospital practice in India.
They are not clinical or legal advice. A clinician should review them (see
data/hospital/gold_review.csv) before results are reported.
"""
from dataclasses import dataclass, field as dc_field

# --------------------------------------------------------------------------- fields
# key: (label, group, sensitivity 1-3)
FIELDS = {
    # identity
    "full_name": ("Full name", "identity", 1),
    "date_of_birth": ("Date of birth / age", "identity", 1),
    "gender": ("Gender", "identity", 1),
    "photo": ("Photograph", "identity", 2),
    "hospital_patient_id": ("Hospital patient ID (UHID)", "identity", 1),
    "abha_number": ("ABHA health ID", "government_id", 2),
    "aadhaar_number": ("Aadhaar number", "government_id", 3),
    "pan_number": ("PAN number", "government_id", 3),
    # contact and family
    "phone_number": ("Phone number", "contact", 1),
    "email": ("Email address", "contact", 1),
    "home_address": ("Home address", "contact", 2),
    "emergency_contact": ("Emergency contact", "contact", 2),
    "guardian_details": ("Parent / guardian details", "family", 2),
    "marital_status": ("Marital status", "family", 2),
    # financial and employment
    "insurance_policy_details": ("Insurance policy details", "financial", 2),
    "bank_account_details": ("Bank account details", "financial", 3),
    "payment_card_details": ("Payment card details", "financial", 3),
    "income_details": ("Income details", "financial", 3),
    "employer_name": ("Employer name", "employment", 1),
    "occupation": ("Occupation", "employment", 1),
    # clinical
    "chief_complaint": ("Presenting symptoms", "clinical", 2),
    "vital_signs": ("Vital signs", "clinical", 2),
    "height_weight": ("Height and weight", "clinical", 1),
    "blood_group": ("Blood group", "clinical", 2),
    "allergies": ("Allergies", "clinical", 2),
    "current_medications": ("Current medications", "clinical", 2),
    "current_diagnosis": ("Current diagnosis", "clinical", 3),
    "prescriptions": ("Prescription / test order", "clinical", 2),
    "past_medical_history": ("Past medical history", "clinical", 3),
    "family_medical_history": ("Family medical history", "clinical", 3),
    "lab_reports_current": ("Lab reports (this episode)", "clinical", 2),
    "lab_reports_past": ("Past lab reports", "clinical", 3),
    "imaging_reports": ("Imaging reports (X-ray, CT, MRI)", "clinical", 2),
    "surgery_notes": ("Surgery / procedure notes", "clinical", 3),
    "discharge_summary": ("Discharge summary", "clinical", 3),
    "vaccination_record": ("Vaccination record", "clinical", 2),
    "medical_fitness_status": ("Medical fitness status (fit / unfit)", "clinical", 2),
    "pregnancy_status": ("Pregnancy status", "clinical", 3),
    # special categories of health data
    "mental_health_records": ("Mental health records", "special_health", 3),
    "hiv_status": ("HIV status", "special_health", 3),
    "sexual_reproductive_history": ("Sexual and reproductive history", "special_health", 3),
    "genetic_test_results": ("Genetic test results", "special_health", 3),
    "substance_use_history": ("Alcohol / substance use history", "special_health", 3),
    "disability_status": ("Disability status", "special_health", 3),
    # other personal data
    "religion": ("Religion", "other", 3),
    "caste": ("Caste / category", "other", 3),
}
SPECIAL_FIELDS = {k for k, v in FIELDS.items() if v[1] == "special_health"}
IDENTIFIERS = {"full_name", "phone_number", "email", "home_address", "aadhaar_number", "pan_number",
               "abha_number", "hospital_patient_id", "photo", "emergency_contact", "guardian_details"}

GROUP_LABELS = {
    "identity": "identity data", "government_id": "government ID", "contact": "contact data",
    "family": "family data", "financial": "financial data", "employment": "employment data",
    "clinical": "clinical data", "special_health": "sensitive health data", "other": "other personal data",
    "unknown": "unrecognised data",
}
SENSITIVITY_LABELS = {1: "low", 2: "medium", 3: "high"}

# ------------------------------------------------------------------ requester roles
REQUESTER_ROLES = {
    "treating_doctor": "Treating doctor",
    "nurse": "Ward nurse",
    "front_office": "Hospital front office",
    "laboratory": "Pathology laboratory",
    "radiology": "Radiology department",
    "pharmacy": "Hospital pharmacy",
    "billing_desk": "Billing desk",
    "insurer_tpa": "Insurance company / TPA",
    "referral_hospital": "Referral hospital",
    "clinical_researcher": "Clinical researcher",
    "hospital_marketing": "Hospital marketing team",
    "police": "Police (medico-legal)",
    "employer": "Patient's employer",
    "public_health_program": "Government public-health programme",
}

# --------------------------------------------------------------- patient categories
PATIENT_CATEGORIES = {
    "adult": "Adult",
    "minor": "Minor (under 18)",
    "senior_citizen": "Senior citizen",
    "pregnant_patient": "Pregnant patient",
    "mental_health_patient": "Mental-health patient",
}


# ------------------------------------------------------------------------- purposes
@dataclass
class Purpose:
    label: str
    role: str
    action: str                      # "... needed to <action>"
    max_days: int
    necessary: dict                  # field -> custom reason or None
    optional: dict                   # field -> custom reason or None
    clinical: bool = True            # whether a medical condition can unlock fields
    train_phrases: list = dc_field(default_factory=list)
    test_phrases: list = dc_field(default_factory=list)


def _f(spec):
    """'a b c' -> {a: None, ...}; dicts pass through."""
    if isinstance(spec, dict):
        return spec
    return {k: None for k in spec.split()}


P = {}
P["opd_consultation"] = Purpose(
    "Outpatient consultation", "treating_doctor", "examine and treat the patient in the outpatient clinic", 90,
    _f("full_name date_of_birth gender hospital_patient_id phone_number chief_complaint vital_signs allergies "
       "current_medications past_medical_history"),
    {"height_weight": None, "blood_group": None, "lab_reports_past": "Useful when the doctor needs earlier test trends.",
     "family_medical_history": "Relevant only for conditions that run in families.",
     "vaccination_record": None, "abha_number": "Only needed to pull records from other providers through ABDM.",
     "imaging_reports": "Only if earlier scans relate to the complaint.", "occupation": "Only if the illness may be work-related."},
    train_phrases=["Outpatient consultation for {cond}", "OPD visit with the physician regarding {cond}",
                   "Doctor consultation to diagnose and treat {cond}", "First visit to the clinic for {cond}",
                   "Routine outpatient review of {cond}", "Specialist OPD appointment about {cond}",
                   "Examination in the general medicine OPD for {cond}"],
    test_phrases=["The doctor wants to see you in the clinic about {cond}",
                  "Walk-in appointment so the physician can assess {cond}",
                  "Clinic visit to work out a treatment plan for {cond}"],
)
P["inpatient_admission"] = Purpose(
    "Inpatient admission", "front_office", "register the patient for admission to a ward", 30,
    _f("full_name date_of_birth gender phone_number home_address emergency_contact hospital_patient_id"),
    {"photo": "Some hospitals use it to identify admitted patients.", "abha_number": None,
     "aadhaar_number": "Only as one of several accepted ID proofs; another ID can be used.",
     "insurance_policy_details": "Only if the stay will be billed to insurance.", "email": None,
     "current_diagnosis": "The admitting diagnosis usually comes from the doctor, not the front office."},
    clinical=False,
    train_phrases=["Admission registration for a ward bed for {cond}", "Registering the patient for inpatient admission due to {cond}",
                   "Front-office admission formalities for {cond}", "Creating an inpatient file for {cond}",
                   "Admitting the patient to the general ward for {cond}", "IPD admission paperwork for {cond}"],
    test_phrases=["Getting you admitted to a room for {cond}", "Paperwork so you can stay in hospital for {cond}",
                  "Booking a hospital bed and opening an admission record for {cond}"],
)
P["surgery_planning"] = Purpose(
    "Surgery planning", "treating_doctor", "plan the operation and anaesthesia safely", 60,
    _f("full_name date_of_birth gender hospital_patient_id current_diagnosis past_medical_history allergies "
       "current_medications lab_reports_current imaging_reports blood_group vital_signs height_weight emergency_contact"),
    {"family_medical_history": "Only relevant if there is a family history of anaesthesia problems.",
     "lab_reports_past": None,
     "substance_use_history": "Smoking and alcohol can affect anaesthesia, so the anaesthetist may ask."},
    train_phrases=["Pre-operative assessment before surgery for {cond}", "Planning the operation for {cond}",
                   "Surgical work-up and anaesthesia check for {cond}", "Pre-anaesthetic evaluation for {cond}",
                   "Preparing the patient for an operation for {cond}", "Surgeon's planning review for {cond}"],
    test_phrases=["Getting everything ready before your operation for {cond}",
                  "Checks the surgical team runs before operating on {cond}",
                  "Fitness for surgery and anaesthesia for {cond}"],
)
P["nursing_care"] = Purpose(
    "Inpatient nursing care", "nurse", "give safe day-to-day nursing care on the ward", 30,
    _f("full_name hospital_patient_id date_of_birth vital_signs allergies current_medications prescriptions "
       "current_diagnosis emergency_contact"),
    {"height_weight": None, "blood_group": None, "gender": None,
     "disability_status": "Only if the patient needs help with mobility or communication."},
    train_phrases=["Ward nursing care during the hospital stay for {cond}", "Nursing chart and medication rounds for {cond}",
                   "Day-to-day inpatient nursing for {cond}", "Monitoring the admitted patient with {cond}",
                   "Nursing handover for a patient admitted with {cond}"],
    test_phrases=["Looking after you on the ward while you recover from {cond}",
                  "Nurses checking on you and giving medicines for {cond}",
                  "Bedside care during your admission for {cond}"],
)
P["lab_test"] = Purpose(
    "Laboratory test", "laboratory", "collect the sample, run the ordered test and report it", 14,
    _f("full_name date_of_birth gender hospital_patient_id prescriptions"),
    {"phone_number": "Only to send the report.", "email": "Only to send the report.",
     "current_medications": "Some medicines change test results.", "current_diagnosis": "Gives clinical context for interpreting results."},
    clinical=False,
    train_phrases=["Blood test ordered for {cond}", "Running the lab investigations for {cond}",
                   "Pathology sample collection for {cond}", "Diagnostic lab tests related to {cond}",
                   "Processing a blood and urine test for {cond}", "Laboratory work-up for {cond}"],
    test_phrases=["The lab needs to run your blood work for {cond}", "Giving a sample at the lab for {cond}",
                  "Tests the doctor asked the lab to do for {cond}"],
)
P["radiology_scan"] = Purpose(
    "Radiology scan", "radiology", "perform the scan safely and report it", 14,
    _f("full_name date_of_birth gender hospital_patient_id prescriptions current_diagnosis allergies"),
    {"imaging_reports": "Earlier scans help compare changes.", "height_weight": "Needed only for contrast dosing.",
     "lab_reports_current": "Kidney function is checked before contrast scans."},
    clinical=False,
    train_phrases=["X-ray imaging for {cond}", "CT scan ordered for {cond}", "MRI scan to investigate {cond}",
                   "Ultrasound examination for {cond}", "Radiology appointment for {cond}", "Scan requested by the doctor for {cond}"],
    test_phrases=["Getting a scan done to look into {cond}", "Imaging the department will do for {cond}",
                  "Pictures of the affected area for {cond}"],
)
P["medicine_dispensing"] = Purpose(
    "Medicine dispensing", "pharmacy", "dispense the prescribed medicines safely", 7,
    _f("full_name hospital_patient_id prescriptions allergies"),
    {"date_of_birth": "Helps check age-appropriate doses.", "current_medications": "Helps check drug interactions.",
     "phone_number": "Only to tell the patient when medicines are ready.", "height_weight": "Only for weight-based doses.",
     "current_diagnosis": "Usually not needed because the prescription already says what to give."},
    clinical=False,
    train_phrases=["Pharmacy dispensing medicines prescribed for {cond}", "Issuing the prescribed drugs for {cond}",
                   "Hospital pharmacy filling the prescription for {cond}", "Medicine collection at the pharmacy for {cond}",
                   "Dispensing discharge medicines for {cond}"],
    test_phrases=["Picking up your tablets for {cond}", "The pharmacist giving out your medicines for {cond}",
                  "Getting the drugs on your prescription for {cond}"],
)
P["discharge_billing"] = Purpose(
    "Discharge billing", "billing_desk", "prepare the final bill and receipt", 30,
    _f("full_name hospital_patient_id phone_number home_address"),
    {"insurance_policy_details": "Only if part of the bill goes to insurance.", "email": "Only to email the receipt.",
     "pan_number": "Only for large cash payments where tax rules ask for it.",
     "payment_card_details": "Only if paying by card at the desk."},
    clinical=False,
    train_phrases=["Final bill at discharge after treatment for {cond}", "Billing desk settlement after {cond}",
                   "Preparing the discharge invoice for {cond}", "Payment and receipt at discharge for {cond}",
                   "Closing the hospital account after {cond}"],
    test_phrases=["Paying the hospital bill before going home after {cond}", "The billing team finishing your account for {cond}",
                  "Invoice and payment for your stay for {cond}"],
)
P["cashless_claim"] = Purpose(
    "Cashless insurance claim", "insurer_tpa", "approve and settle the cashless claim for this admission", 90,
    _f("full_name date_of_birth gender insurance_policy_details hospital_patient_id current_diagnosis "
       "discharge_summary lab_reports_current"),
    {"imaging_reports": "Only if scans support the diagnosis.", "surgery_notes": "Only if a procedure was done.",
     "past_medical_history": "Only to check pre-existing conditions under the policy terms.",
     "phone_number": None, "abha_number": None, "aadhaar_number": "Only if the insurer's KYC requires it."},
    train_phrases=["Cashless claim for hospitalisation due to {cond}", "TPA pre-authorisation for {cond}",
                   "Insurance cashless approval for treatment of {cond}", "Settling the cashless claim for {cond}",
                   "Health insurance claim processing for {cond}", "Cashless hospitalisation claim review for {cond}"],
    test_phrases=["Your insurer paying the hospital directly for {cond}", "Getting the insurance to cover your stay for {cond}",
                  "The TPA checking your claim for {cond}"],
)
P["reimbursement_claim"] = Purpose(
    "Reimbursement insurance claim", "insurer_tpa", "verify and reimburse the hospital expenses", 90,
    _f("full_name date_of_birth gender insurance_policy_details hospital_patient_id current_diagnosis "
       "discharge_summary lab_reports_current bank_account_details"),
    {"imaging_reports": "Only if scans support the diagnosis.", "surgery_notes": "Only if a procedure was done.",
     "past_medical_history": "Only to check pre-existing conditions under the policy terms.",
     "phone_number": None, "pan_number": "Only for high-value payouts that need tax KYC.",
     "aadhaar_number": "Only if the insurer's KYC requires it."},
    train_phrases=["Reimbursement claim for expenses of {cond}", "Insurance refund for treatment bills of {cond}",
                   "Claiming back hospital costs for {cond}", "Mediclaim reimbursement for {cond}",
                   "Processing the reimbursement claim for {cond}"],
    test_phrases=["Getting your money back from the insurer for {cond}", "Insurer repaying the bills you paid for {cond}",
                  "Claim refund after you paid for {cond}"],
)
P["referral_transfer"] = Purpose(
    "Referral to another hospital", "referral_hospital", "continue care safely at the receiving hospital", 60,
    _f("full_name date_of_birth gender current_diagnosis allergies current_medications lab_reports_current "
       "imaging_reports vital_signs past_medical_history blood_group emergency_contact"),
    {"surgery_notes": "Only if a procedure was done.", "lab_reports_past": None, "family_medical_history": None,
     "abha_number": None, "vaccination_record": None},
    train_phrases=["Referral to a higher centre for {cond}", "Transferring the patient to another hospital for {cond}",
                   "Inter-hospital transfer for specialist care of {cond}", "Referral letter and records for {cond}",
                   "Shifting the patient to a tertiary hospital for {cond}"],
    test_phrases=["Moving you to a bigger hospital to treat {cond}", "Sending your case to specialists elsewhere for {cond}",
                  "Another hospital taking over your care for {cond}"],
)
P["retrospective_research"] = Purpose(
    "Retrospective research study", "clinical_researcher", "analyse de-identified records for the study", 365,
    _f("date_of_birth gender current_diagnosis lab_reports_current current_medications"),
    {"lab_reports_past": None, "height_weight": None, "vital_signs": None, "family_medical_history": None},
    train_phrases=["Retrospective research study on patients with {cond}", "Research analysis of hospital records about {cond}",
                   "Academic study of treatment outcomes in {cond}", "Clinical audit and research on {cond}",
                   "Data analysis for a published study on {cond}"],
    test_phrases=["Researchers looking at past cases of {cond}", "A university study using records of {cond}",
                  "Learning from earlier patients treated for {cond}"],
)
P["telemedicine_followup"] = Purpose(
    "Telemedicine follow-up", "treating_doctor", "review the patient's progress remotely", 90,
    _f("full_name hospital_patient_id phone_number current_diagnosis prescriptions current_medications chief_complaint"),
    {"email": None, "lab_reports_current": None, "vital_signs": None, "allergies": None,
     "home_address": "Only if medicines will be delivered."},
    train_phrases=["Video follow-up consultation for {cond}", "Teleconsultation review of {cond}",
                   "Online follow-up with the doctor for {cond}", "Remote monitoring call for {cond}",
                   "Telemedicine check-in after treatment of {cond}"],
    test_phrases=["A video call with your doctor about {cond}", "Checking on you over the phone after {cond}",
                  "Follow-up without coming to the clinic for {cond}"],
)
P["appointment_reminders"] = Purpose(
    "Appointment reminders", "front_office", "send appointment reminders", 180,
    _f("full_name phone_number"),
    {"email": None, "hospital_patient_id": None},
    clinical=False,
    train_phrases=["SMS reminders for upcoming appointments about {cond}", "Appointment reminder service for {cond}",
                   "Reminder messages for follow-up visits for {cond}", "Booking confirmations and reminders for {cond}"],
    test_phrases=["Texts so you don't miss your next visit for {cond}", "Letting you know when your appointment for {cond} is",
                  "Reminders before your check-up for {cond}"],
)
P["health_camp_marketing"] = Purpose(
    "Health camp and promotions", "hospital_marketing", "invite the patient to health camps and offers", 180,
    _f("phone_number"),
    {"full_name": None, "email": None, "date_of_birth": "Only for age-based screening camps."},
    clinical=False,
    train_phrases=["Promotional messages about health check-up packages for {cond}",
                   "Inviting patients to a free health camp on {cond}", "Marketing campaign for screening of {cond}",
                   "Hospital offers and newsletters about {cond}", "Promoting a new clinic for {cond}"],
    test_phrases=["Telling you about discounts on check-ups for {cond}", "Adverts for the hospital's {cond} programme",
                  "Inviting you to an awareness event about {cond}"],
)
P["medico_legal_report"] = Purpose(
    "Medico-legal report", "police", "prepare the medico-legal record of the injury", 30,
    _f("full_name date_of_birth gender current_diagnosis imaging_reports"),
    {"home_address": None, "photo": None, "lab_reports_current": "Only if tests such as alcohol levels relate to the case.",
     "discharge_summary": None},
    clinical=False,
    train_phrases=["Medico-legal case report for {cond}", "Police request for injury records after {cond}",
                   "MLC documentation following {cond}", "Injury certificate for the police regarding {cond}"],
    test_phrases=["The police asking about injuries from {cond}", "Records for a legal case about {cond}",
                  "Official injury report for {cond}"],
)
P["fitness_certificate"] = Purpose(
    "Fitness-to-work certificate", "employer", "confirm whether the employee is fit to work", 30,
    _f("full_name medical_fitness_status"),
    {"date_of_birth": None, "blood_group": "Some workplaces keep it for emergencies.",
     "vaccination_record": "Only for jobs that require specific vaccines.", "employer_name": None},
    clinical=False,
    train_phrases=["Employer asking for a fitness certificate after {cond}", "Return-to-work clearance after {cond}",
                   "Pre-employment medical fitness check related to {cond}", "Sick-leave verification after {cond}"],
    test_phrases=["Your company wants to know if you can work after {cond}", "Clearance to join duty after {cond}",
                  "Proof for HR that you recovered from {cond}"],
)
P["vaccination_registry"] = Purpose(
    "Vaccination registry", "public_health_program", "record the vaccination in the government registry", 365,
    _f("full_name date_of_birth gender vaccination_record phone_number"),
    {"abha_number": None, "aadhaar_number": "Only as one of several accepted IDs."},
    clinical=False,
    train_phrases=["Updating the immunisation registry for {cond}", "Government vaccination record for {cond}",
                   "Recording the dose in the national vaccine portal for {cond}", "Vaccination certificate for {cond}"],
    test_phrases=["Putting your vaccine dose on the government system for {cond}",
                  "Official record that you were vaccinated against {cond}",
                  "Certificate for your {cond} vaccine"],
)
P["disease_surveillance"] = Purpose(
    "Disease surveillance report", "public_health_program", "report the notifiable disease to public-health authorities", 180,
    _f("date_of_birth gender home_address current_diagnosis lab_reports_current"),
    {"full_name": "Only if the programme must follow up the patient.", "phone_number": "Only for contact tracing."},
    clinical=False,
    train_phrases=["Notifiable disease report for {cond}", "Public-health surveillance notification of {cond}",
                   "Reporting a confirmed case of {cond} to the health department", "Outbreak monitoring report for {cond}"],
    test_phrases=["Telling the health department about a case of {cond}", "Government tracking of {cond} cases",
                  "Official case report so authorities can respond to {cond}"],
)
PURPOSES = P

# ------------------------------------------------------------------------ conditions
@dataclass
class Condition:
    text: list                 # how the condition is written in a purpose
    unlocks: tuple = ()        # fields that become necessary for clinical purposes
    surveillance: bool = False # valid for disease surveillance
    vaccine: bool = False      # valid for vaccination registry
    injury: bool = False       # valid for medico-legal reports
    female_only: bool = False


CONDITIONS = {
    "appendicitis": Condition(["appendicitis", "appendix surgery", "an appendectomy"], ("surgery_notes",)),
    "fracture": Condition(["a fractured arm", "a leg fracture", "a broken wrist"], ("imaging_reports",), injury=True),
    "road_accident": Condition(["a road accident injury", "injuries from a bike accident"], ("imaging_reports",), injury=True),
    "diabetes": Condition(["type 2 diabetes", "diabetes management", "high blood sugar"], ("lab_reports_past",)),
    "hypertension": Condition(["high blood pressure", "hypertension"], ()),
    "dengue": Condition(["dengue fever", "suspected dengue"], (), surveillance=True),
    "tuberculosis": Condition(["tuberculosis", "pulmonary TB"], ("imaging_reports",), surveillance=True),
    "malaria": Condition(["malaria", "suspected malaria"], (), surveillance=True),
    "pneumonia": Condition(["pneumonia", "a chest infection"], ("imaging_reports",)),
    "cataract": Condition(["cataract surgery", "a cataract operation"], ("surgery_notes",)),
    "knee_replacement": Condition(["knee replacement", "a knee replacement surgery"], ("imaging_reports", "surgery_notes")),
    "heart_bypass": Condition(["heart bypass surgery", "coronary bypass"], ("imaging_reports", "surgery_notes", "lab_reports_past")),
    "kidney_dialysis": Condition(["kidney dialysis", "chronic kidney disease"], ("lab_reports_past",)),
    "hiv": Condition(["HIV treatment", "antiretroviral therapy for HIV"], ("hiv_status",)),
    "depression": Condition(["depression", "clinical depression"], ("mental_health_records",)),
    "schizophrenia": Condition(["schizophrenia", "a psychotic episode"], ("mental_health_records",)),
    "childbirth": Condition(["childbirth", "a caesarean delivery", "a normal delivery"],
                            ("pregnancy_status", "sexual_reproductive_history"), female_only=True),
    "ivf": Condition(["IVF treatment", "fertility treatment"], ("sexual_reproductive_history",), female_only=True),
    "thalassemia": Condition(["thalassemia", "genetic counselling for thalassemia"], ("genetic_test_results",)),
    "de_addiction": Condition(["alcohol de-addiction", "alcohol dependence treatment"], ("substance_use_history",)),
    "covid_vaccine": Condition(["COVID-19", "the COVID-19 booster"], (), vaccine=True),
    "hepatitis_b_vaccine": Condition(["hepatitis B", "the hepatitis B vaccine"], (), vaccine=True),
    "routine_checkup": Condition(["a routine health check-up", "a general check-up"], ()),
    "migraine": Condition(["migraine", "recurring headaches"], ()),
}
MENTAL_CONDITIONS = {"depression", "schizophrenia"}

# Conditions that NEVER appear in training. They are used only in the challenge test
# split, to measure whether a model can work out (from general medical knowledge) that,
# for example, "bipolar disorder" makes mental-health records relevant.
UNSEEN_CONDITIONS = {
    "bipolar_disorder": Condition(["bipolar disorder"], ("mental_health_records",)),
    "anxiety_disorder": Condition(["generalised anxiety disorder", "panic attacks"], ("mental_health_records",)),
    "sickle_cell": Condition(["sickle cell anaemia"], ("genetic_test_results",)),
    "huntington": Condition(["genetic testing for Huntington's disease"], ("genetic_test_results",)),
    "opioid_addiction": Condition(["opioid addiction treatment", "drug de-addiction"], ("substance_use_history",)),
    "tobacco_cessation": Condition(["tobacco cessation"], ("substance_use_history",)),
    "hiv_prep": Condition(["HIV pre-exposure prophylaxis (PrEP)"], ("hiv_status",)),
    "hip_replacement": Condition(["hip replacement surgery"], ("imaging_reports", "surgery_notes")),
    "gallbladder": Condition(["gallbladder removal", "a cholecystectomy"], ("surgery_notes",)),
    "kidney_stone": Condition(["kidney stone surgery"], ("imaging_reports", "surgery_notes")),
    "antenatal": Condition(["an antenatal check-up", "pregnancy care"], ("pregnancy_status", "sexual_reproductive_history"),
                           female_only=True),
    "stroke": Condition(["stroke rehabilitation", "a stroke"], ("imaging_reports",)),
    "asthma": Condition(["asthma", "an asthma attack"], ()),
    "chikungunya": Condition(["chikungunya"], (), surveillance=True),
    "typhoid": Condition(["typhoid fever"], (), surveillance=True),
    "rabies_vaccine": Condition(["the rabies vaccine"], (), vaccine=True),
    "assault_injury": Condition(["injuries from an assault", "a dog bite injury"], ("imaging_reports",), injury=True),
}
ALL_CONDITIONS = {**CONDITIONS, **UNSEEN_CONDITIONS}

# Field names never used in training (challenge split only), mapped to the field they mean.
FIELD_SYNONYMS = {
    "psychiatric_notes": "mental_health_records", "counselling_notes": "mental_health_records",
    "hiv_test_result": "hiv_status", "std_test_results": "sexual_reproductive_history",
    "dna_test_report": "genetic_test_results", "smoking_and_alcohol_habits": "substance_use_history",
    "pregnancy_test_result": "pregnancy_status", "hba1c_history": "lab_reports_past",
    "xray_and_mri_reports": "imaging_reports", "operation_notes": "surgery_notes",
    "blood_test_results": "lab_reports_current", "discharge_card": "discharge_summary",
    "previous_illnesses": "past_medical_history", "bp_and_pulse": "vital_signs",
    "drug_allergies": "allergies", "medicine_list": "current_medications",
    "fitness_report": "medical_fitness_status", "patient_uhid": "hospital_patient_id",
    "aadhaar_card_copy": "aadhaar_number", "mobile_number": "phone_number",
    "residential_address": "home_address", "parent_contact": "guardian_details",
    "insurance_card": "insurance_policy_details", "bank_passbook": "bank_account_details",
    "salary_slip": "income_details", "community_certificate": "caste",
}


def conditions_for(purpose_key, patient_category, pool=None):
    """Conditions that make sense for a purpose and patient (from CONDITIONS by default)."""
    out = []
    for key, c in (pool or CONDITIONS).items():
        if purpose_key == "disease_surveillance" and not c.surveillance:
            continue
        if purpose_key == "vaccination_registry" and not c.vaccine:
            continue
        if purpose_key != "vaccination_registry" and c.vaccine:
            continue
        if purpose_key == "medico_legal_report" and not c.injury:
            continue
        if purpose_key == "fitness_certificate" and key in ("childbirth", "ivf", "hiv", "thalassemia"):
            continue
        if c.female_only and patient_category in ("minor",):
            continue
        if key in ("childbirth", "antenatal") and patient_category not in ("pregnant_patient", "adult"):
            continue
        out.append(key)
    return out


# --------------------------------------------------------------------- labelling
@dataclass
class Context:
    purpose: str
    patient_category: str = "adult"
    condition: str = None     # key into CONDITIONS, or None


def _label(f):
    return FIELDS[f][0]


def label_field(ctx: Context, f: str):
    """Decision for one field in one context: ('necessary'|'optional'|'excessive', reason)."""
    p = PURPOSES[ctx.purpose]
    cond = ALL_CONDITIONS.get(ctx.condition) if ctx.condition else None
    cat = ctx.patient_category
    name = _label(f)
    role = REQUESTER_ROLES[p.role].lower()

    # ---- children: targeted marketing is not allowed (DPDP Act s.9(3))
    if cat == "minor" and ctx.purpose == "health_camp_marketing":
        return "excessive", "The patient is a minor; advertising aimed at children is not allowed under the DPDP Act."

    # ---- context that makes a field necessary
    if cat == "minor" and f == "guardian_details" and ctx.purpose not in ("retrospective_research", "disease_surveillance"):
        return "necessary", "The patient is a minor, so the parent or guardian must be identified and give consent."
    if cat == "minor" and ctx.purpose == "medicine_dispensing" and f in ("date_of_birth", "height_weight"):
        return "necessary", "Children's medicine doses depend on age and weight."
    if cat == "senior_citizen" and f == "emergency_contact" and ctx.purpose in (
            "opd_consultation", "telemedicine_followup", "nursing_care", "surgery_planning"):
        return "necessary", "For a senior citizen, a family contact is needed in case of an emergency."
    if cat == "senior_citizen" and ctx.purpose == "medicine_dispensing" and f == "current_medications":
        return "necessary", "Older patients often take several medicines, so interactions must be checked."
    if cat == "pregnant_patient" and f == "pregnancy_status" and ctx.purpose in (
            "radiology_scan", "medicine_dispensing", "surgery_planning", "opd_consultation", "lab_test", "nursing_care"):
        return "necessary", "The patient is pregnant, which changes which scans, medicines and procedures are safe."
    if cat == "mental_health_patient" and f == "mental_health_records" and ctx.purpose in (
            "opd_consultation", "telemedicine_followup", "nursing_care", "referral_transfer"):
        return "necessary", "The patient is under mental-health care, so the treating team needs this history."
    if cond and p.clinical and f in cond.unlocks:
        return "necessary", f"Directly relevant because this request is about {cond.text[0]}."

    # ---- the purpose's own lists
    if f in p.necessary:
        return "necessary", p.necessary[f] or f"Needed to {p.action}."
    if f in p.optional:
        # identifiers stay optional; sensitive optional fields keep their reason
        return "optional", p.optional[f] or f"Sometimes useful, but not required to {p.action}; share only if asked to explain why."

    # ---- everything else is excessive, with the most specific reason available
    base = f"Not needed to {p.action}."
    if ctx.purpose == "retrospective_research" and f in IDENTIFIERS:
        return "excessive", base + " Research should use de-identified data, so identifiers are not required."
    if f == "pregnancy_status" and p.role == "employer":
        return "excessive", base + " Asking an employer for pregnancy status risks discrimination."
    if f in SPECIAL_FIELDS or f in ("hiv_status", "mental_health_records"):
        tail = " It is highly sensitive health data"
        if cond and p.clinical:
            tail += f" and is unrelated to {cond.text[0]}"
        return "excessive", base + tail + "."
    if f in ("religion", "caste"):
        return "excessive", base + " It has no bearing on care and could lead to discrimination."
    if FIELDS[f][1] == "financial" and p.role not in ("billing_desk", "insurer_tpa"):
        return "excessive", base + f" A {role} has no need for financial details."
    if FIELDS[f][1] in ("clinical",) and p.role in ("hospital_marketing", "employer", "front_office"):
        return "excessive", base + f" Medical details should not go to the {role}."
    return "excessive", base


def label_request(ctx: Context, fields):
    return {f: label_field(ctx, f) for f in fields}


def all_labels(ctx: Context):
    return label_request(ctx, FIELDS.keys())


# ------------------------------------------------------------------- helpers
def normalise_field(name: str) -> str:
    return "_".join(str(name).strip().lower().replace("-", " ").replace("/", " ").split())


def field_info(name: str) -> dict:
    key = normalise_field(name)
    if key in FIELDS:
        label, group, sensitivity = FIELDS[key]
        return {"field": key, "label": label, "group": group, "sensitivity": sensitivity, "recognised": True}
    tokens = set(key.split("_"))
    best, best_overlap = None, 0
    for known, (_, group, sensitivity) in FIELDS.items():
        overlap = len(tokens & set(known.split("_")))
        if overlap > best_overlap:
            best, best_overlap = (group, sensitivity), overlap
    group, sensitivity = best if best else ("unknown", 2)
    return {"field": key, "label": key.replace("_", " ").capitalize(), "group": group,
            "sensitivity": sensitivity, "recognised": False}


def detect_condition(text: str):
    """Best-effort keyword match of a condition in free text (used by the rule baseline and safety guard)."""
    t = (text or "").lower()
    for key, c in CONDITIONS.items():
        for phrase in c.text:
            core = phrase.lower().replace("a ", "", 1) if phrase.lower().startswith("a ") else phrase.lower()
            if core in t:
                return key
    return None


def _validate():
    for k, p in PURPOSES.items():
        assert p.role in REQUESTER_ROLES, k
        for f in list(p.necessary) + list(p.optional):
            assert f in FIELDS, f"{k}: {f}"
        assert not set(p.necessary) & set(p.optional), k
        assert len(p.train_phrases) >= 4 and len(p.test_phrases) >= 3, k
    for k, c in ALL_CONDITIONS.items():
        for f in c.unlocks:
            assert f in FIELDS, f"{k}: {f}"


    for syn, canon in FIELD_SYNONYMS.items():
        assert canon in FIELDS and syn not in FIELDS, syn
    assert not set(CONDITIONS) & set(UNSEEN_CONDITIONS)


_validate()
