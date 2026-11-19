"""Knowledge base for the over-collection detector.

Two things live here:

1. FIELDS   - a taxonomy of personal-data types with a group and a sensitivity level.
2. PURPOSES - common purposes, each with the data that is normally necessary, the data
              that is sometimes justified (optional), a typical maximum access period,
              and example phrasings used to build the training dataset.

This is the "rules" half of the hybrid detector, and it is also the source of labels for
the synthetic training set. The entries are the author's judgement of common practice in
India, not legal advice: review and adjust them for your own report.
"""

# sensitivity: 1 = low, 2 = medium, 3 = high
FIELDS = {
    # identity
    "full_name": ("Full name", "identity", 1),
    "date_of_birth": ("Date of birth", "identity", 2),
    "gender": ("Gender", "identity", 2),
    "photo": ("Photograph", "identity", 2),
    "signature": ("Signature", "identity", 2),
    "aadhaar_number": ("Aadhaar number", "government_id", 3),
    "pan_number": ("PAN number", "government_id", 3),
    "passport_number": ("Passport number", "government_id", 3),
    "voter_id": ("Voter ID", "government_id", 3),
    "driving_licence": ("Driving licence", "government_id", 3),
    # contact
    "email": ("Email address", "contact", 1),
    "phone_number": ("Phone number", "contact", 1),
    "home_address": ("Home address", "contact", 2),
    "delivery_address": ("Delivery address", "contact", 2),
    "emergency_contact": ("Emergency contact", "contact", 2),
    # financial
    "bank_account_number": ("Bank account number", "financial", 3),
    "bank_statement": ("Bank statement", "financial", 3),
    "income_details": ("Income details", "financial", 3),
    "salary_slip": ("Salary slip", "financial", 3),
    "credit_score": ("Credit score", "financial", 3),
    "card_details": ("Card details", "financial", 3),
    "upi_id": ("UPI ID", "financial", 2),
    "tax_returns": ("Income tax returns", "financial", 3),
    "investment_details": ("Investment details", "financial", 3),
    # health
    "medical_records": ("Medical records", "health", 3),
    "prescriptions": ("Prescriptions", "health", 3),
    "blood_group": ("Blood group", "health", 2),
    "health_insurance_policy": ("Health insurance policy", "health", 2),
    "disability_status": ("Disability status", "health", 3),
    "vaccination_record": ("Vaccination record", "health", 2),
    # education and employment
    "marksheet": ("Marksheet", "education", 2),
    "degree_certificate": ("Degree certificate", "education", 2),
    "student_id": ("Student ID", "education", 1),
    "resume": ("Resume / CV", "employment", 1),
    "employment_history": ("Employment history", "employment", 2),
    "employer_name": ("Employer name", "employment", 1),
    # device and behaviour
    "precise_location": ("Precise location", "device", 3),
    "contacts_list": ("Phone contacts list", "device", 3),
    "browsing_history": ("Browsing history", "device", 3),
    "call_logs": ("Call logs", "device", 3),
    "sms_messages": ("SMS messages", "device", 3),
    "photo_gallery": ("Photo gallery", "device", 3),
    "microphone_access": ("Microphone access", "device", 3),
    "device_id": ("Device ID", "device", 2),
    "purchase_history": ("Purchase history", "behaviour", 2),
    "social_media_profile": ("Social media profile", "behaviour", 2),
    # biometric and special categories
    "biometric_fingerprint": ("Fingerprint", "biometric", 3),
    "biometric_face": ("Face scan", "biometric", 3),
    "religion": ("Religion", "special", 3),
    "caste": ("Caste / category", "special", 3),
    "political_views": ("Political views", "special", 3),
    "sexual_orientation": ("Sexual orientation", "special", 3),
    "criminal_record": ("Criminal record", "special", 3),
    "marital_status": ("Marital status", "family", 2),
    "family_details": ("Family details", "family", 2),
    "vehicle_registration": ("Vehicle registration", "identity", 2),
}

GROUP_LABELS = {
    "identity": "identity data",
    "government_id": "government ID data",
    "contact": "contact data",
    "financial": "financial data",
    "health": "health data",
    "education": "education data",
    "employment": "employment data",
    "device": "device data",
    "behaviour": "behavioural data",
    "biometric": "biometric data",
    "special": "special-category data",
    "family": "family data",
    "unknown": "unrecognised data",
}

SENSITIVITY_LABELS = {1: "low", 2: "medium", 3: "high"}


def _p(label, max_days, necessary, optional, train, test):
    return {
        "label": label,
        "max_days": max_days,
        "necessary": set(necessary.split()),
        "optional": set(optional.split()),
        "train_phrases": train,
        "test_phrases": test,
    }


# `train_phrases` feed the training set. `test_phrases` are worded differently on purpose
# and are never trained on: they are the held-out test of how well the model generalises.
PURPOSES = {
    "job_screening": _p(
        "Job screening",
        90,
        "full_name email phone_number resume marksheet degree_certificate employment_history",
        "date_of_birth home_address photo employer_name student_id",
        [
            "Job screening for a software engineer position",
            "Shortlisting candidates for campus recruitment",
            "Evaluating your application for an open vacancy",
            "Reviewing applicants for an internship role",
            "Screening resumes for hiring",
            "Assessing your suitability for the job you applied to",
            "Recruitment process for graduate trainees",
            "Checking qualifications of candidates before interview",
        ],
        [
            "Our talent team wants to consider you for a role",
            "Placement drive eligibility check for final year students",
            "Deciding whom to call for interviews for the analyst post",
        ],
    ),
    "background_verification": _p(
        "Employment background verification",
        90,
        "full_name date_of_birth home_address employment_history degree_certificate criminal_record",
        "pan_number aadhaar_number employer_name marksheet phone_number email passport_number",
        [
            "Background verification before issuing an offer letter",
            "Pre-employment background check of a selected candidate",
            "Verifying past employment and education claims",
            "Employee background screening by a verification agency",
            "Checking credentials and police records before joining",
            "Reference and antecedent verification for a new hire",
            "Confirming degree and previous employer details",
            "Third party verification of a candidate's history",
        ],
        [
            "Making sure what a new joiner told us about their past is true",
            "Antecedent check for staff being onboarded",
            "Validating a recruit's work record and qualifications",
        ],
    ),
    "payroll_onboarding": _p(
        "Employee onboarding and payroll",
        365,
        "full_name pan_number bank_account_number home_address date_of_birth phone_number email",
        "aadhaar_number emergency_contact photo degree_certificate blood_group signature family_details marital_status",
        [
            "Employee onboarding and salary payment",
            "Setting up payroll for a new employee",
            "Creating your employee record and paying your salary",
            "HR onboarding formalities for new joiners",
            "Processing monthly salary and tax deduction",
            "Adding you to the company payroll system",
            "Staff record creation and provident fund enrolment",
            "Paying wages and filing TDS for employees",
        ],
        [
            "So that HR can pay you every month",
            "Joining formalities for our new team member",
            "Crediting remuneration to workers and deducting tax at source",
        ],
    ),
    "loan_application": _p(
        "Loan application",
        180,
        "full_name date_of_birth pan_number home_address phone_number income_details bank_statement credit_score",
        "aadhaar_number email salary_slip bank_account_number employer_name tax_returns signature photo employment_history",
        [
            "Assessing a personal loan application",
            "Checking eligibility for a home loan",
            "Credit assessment for a loan request",
            "Processing your application for an education loan",
            "Evaluating creditworthiness before lending",
            "Underwriting a vehicle loan",
            "Deciding the loan amount and interest rate you qualify for",
            "Verifying repayment capacity for a credit facility",
        ],
        [
            "Working out whether we can lend you money",
            "Sanctioning a credit line for a borrower",
            "Appraisal of a request for financing a two-wheeler",
        ],
    ),
    "kyc_verification": _p(
        "KYC / bank account opening",
        180,
        "full_name date_of_birth home_address photo pan_number signature",
        "aadhaar_number phone_number email passport_number voter_id driving_licence gender bank_account_number",
        [
            "KYC verification for opening a savings account",
            "Know your customer check for a new bank account",
            "Identity and address verification for a demat account",
            "Completing KYC for a mutual fund investment",
            "Customer due diligence for account opening",
            "Verifying identity before activating a wallet",
            "Mandatory KYC update for your bank account",
            "Proof of identity and address check for a trading account",
        ],
        [
            "Confirming who you are before we open an account for you",
            "Regulatory customer identification for a new depositor",
            "Onboarding an investor onto our brokerage platform",
        ],
    ),
    "medical_consultation": _p(
        "Medical consultation",
        180,
        "full_name date_of_birth gender medical_records prescriptions phone_number",
        "blood_group health_insurance_policy emergency_contact email home_address vaccination_record disability_status",
        [
            "Online medical consultation with a doctor",
            "Diagnosis and treatment at our clinic",
            "Telemedicine appointment with a specialist",
            "Reviewing your health history before surgery",
            "Providing healthcare services at the hospital",
            "Doctor consultation and prescription of medicines",
            "Patient registration for outpatient treatment",
            "Follow-up care for an existing illness",
        ],
        [
            "So the physician can treat you properly",
            "Second opinion from a cardiologist on your condition",
            "Admitting a patient to the ward",
        ],
    ),
    "insurance_claim": _p(
        "Health insurance claim",
        180,
        "full_name health_insurance_policy medical_records bank_account_number phone_number",
        "date_of_birth prescriptions email home_address pan_number aadhaar_number signature",
        [
            "Processing a health insurance claim",
            "Settling a cashless hospitalisation claim",
            "Reimbursement of medical expenses under your policy",
            "Verifying a mediclaim request",
            "Assessing an insurance claim after hospital discharge",
            "Claim settlement for treatment costs",
            "Reviewing documents for an insurance payout",
            "Health cover claim investigation",
        ],
        [
            "Paying you back for the hospital bill under your cover",
            "Adjudicating a policyholder's request for reimbursement",
            "Third party administrator review of a treatment claim",
        ],
    ),
    "ecommerce_delivery": _p(
        "E-commerce order delivery",
        30,
        "full_name delivery_address phone_number",
        "email upi_id card_details purchase_history",
        [
            "Delivering the product you ordered online",
            "Shipping your order to your address",
            "Order fulfilment and delivery updates",
            "Processing and dispatching an online purchase",
            "Courier delivery of your parcel",
            "Completing your shopping order and sending the invoice",
            "Home delivery of items bought on our website",
            "Tracking and delivering your package",
        ],
        [
            "Getting the things you bought to your doorstep",
            "Last mile shipment of a customer's goods",
            "Sending out the item from our warehouse to the buyer",
        ],
    ),
    "food_delivery": _p(
        "Food delivery",
        30,
        "full_name delivery_address phone_number",
        "precise_location email upi_id",
        [
            "Delivering your food order from the restaurant",
            "Bringing your meal to your location",
            "Food delivery and live order tracking",
            "Processing a restaurant takeaway order",
            "Grocery delivery to your home",
            "Dropping your dinner order at your door",
            "Assigning a delivery partner for your food order",
            "Quick delivery of snacks and groceries",
        ],
        [
            "Getting your lunch to you while it is hot",
            "A rider will bring what you ordered from the cafe",
            "Instant delivery of kitchen essentials",
        ],
    ),
    "ride_hailing": _p(
        "Ride booking",
        30,
        "full_name phone_number precise_location",
        "email upi_id card_details emergency_contact",
        [
            "Booking a cab ride to your destination",
            "Matching you with a nearby driver",
            "Taxi pickup and drop service",
            "Auto rickshaw ride booking and fare calculation",
            "Arranging a bike taxi for your trip",
            "Ride hailing and trip tracking",
            "Picking you up from your current location",
            "Airport cab booking",
        ],
        [
            "Sending a car to where you are standing",
            "Getting you a driver for your commute",
            "On-demand transport from point A to point B",
        ],
    ),
    "marketing_newsletter": _p(
        "Marketing newsletter",
        365,
        "email",
        "full_name phone_number",
        [
            "Sending our weekly newsletter",
            "Email updates about new products and offers",
            "Subscribing you to promotional emails",
            "Marketing communication about discounts",
            "Sharing news and offers by email",
            "Monthly newsletter subscription",
            "Notifying you about sales and deals",
            "Promotional campaign messages",
        ],
        [
            "Keeping you posted about what is new with us",
            "Dropping occasional offers into your inbox",
            "Advertising our upcoming launches to subscribers",
        ],
    ),
    "event_registration": _p(
        "Event registration",
        30,
        "full_name email",
        "phone_number student_id employer_name",
        [
            "Registering you for a technical workshop",
            "Conference registration and entry pass",
            "Signing up for a college fest event",
            "Webinar registration",
            "Hackathon participant registration",
            "Booking a seat at a seminar",
            "Issuing a ticket for a cultural event",
            "Enrolling you in a one-day training session",
        ],
        [
            "Putting your name down for the meetup",
            "Reserving your spot at the tech talk",
            "Attendee sign-up for the annual symposium",
        ],
    ),
    "college_admission": _p(
        "College admission",
        180,
        "full_name date_of_birth marksheet photo home_address email phone_number",
        "gender aadhaar_number caste family_details signature degree_certificate disability_status income_details",
        [
            "Processing your application for college admission",
            "Admission to an undergraduate degree programme",
            "Evaluating eligibility for a postgraduate course",
            "University admission and merit list preparation",
            "Enrolment of a student in the engineering programme",
            "Verifying marks for admission counselling",
            "Seat allotment in a degree college",
            "Admission form processing for the new academic year",
        ],
        [
            "Deciding whether to offer you a place on our course",
            "Intake of freshers into the institute",
            "Matriculation of applicants to the BTech batch",
        ],
    ),
    "scholarship_application": _p(
        "Scholarship application",
        180,
        "full_name marksheet income_details bank_account_number student_id",
        "date_of_birth caste aadhaar_number home_address email phone_number family_details disability_status",
        [
            "Assessing a scholarship application",
            "Checking eligibility for a merit scholarship",
            "Awarding financial aid to students",
            "Processing a fee waiver request",
            "Disbursing a scholarship to your bank account",
            "Means-based scholarship evaluation",
            "Selecting students for an education grant",
            "Verifying family income for a fee concession",
        ],
        [
            "Working out if you qualify for help with tuition fees",
            "Stipend award for deserving learners",
            "Bursary selection for students from low income households",
        ],
    ),
    "sim_activation": _p(
        "SIM card activation",
        90,
        "full_name photo home_address aadhaar_number date_of_birth",
        "email passport_number voter_id driving_licence signature biometric_fingerprint phone_number",
        [
            "Activating a new mobile SIM card",
            "Telecom subscriber verification for a new connection",
            "Issuing a prepaid mobile connection",
            "Porting your number to our network",
            "New postpaid connection verification",
            "Subscriber identity check for a broadband connection",
            "eKYC for a mobile number",
            "Replacing a lost SIM card",
        ],
        [
            "Getting your new phone number working",
            "Customer acquisition form for a cellular line",
            "Verifying a subscriber before switching on service",
        ],
    ),
    "travel_booking": _p(
        "Travel booking",
        60,
        "full_name phone_number email",
        "date_of_birth passport_number gender card_details upi_id emergency_contact vaccination_record",
        [
            "Booking a flight ticket",
            "Hotel room reservation",
            "Train ticket booking",
            "Holiday package booking",
            "Issuing a bus ticket for your journey",
            "International flight booking and check-in",
            "Reserving accommodation for your trip",
            "Travel itinerary and ticket confirmation",
        ],
        [
            "Arranging your stay and tickets for the vacation",
            "Getting you a seat on the evening departure",
            "Confirming a traveller's lodging at the resort",
        ],
    ),
    "tenant_verification": _p(
        "Tenant verification",
        365,
        "full_name phone_number aadhaar_number employer_name",
        "photo pan_number email income_details salary_slip family_details criminal_record home_address",
        [
            "Tenant verification for a rental agreement",
            "Renting a flat to a new tenant",
            "Police verification of a tenant",
            "Preparing a rent agreement for an apartment",
            "Screening a prospective tenant for a house",
            "Landlord check before leasing a property",
            "Verification for paying guest accommodation",
            "Leasing a house and registering the tenancy",
        ],
        [
            "Before we hand over the keys to the flat",
            "Vetting someone who wants to move into our property",
            "Drawing up a leave and licence deed for an occupant",
        ],
    ),
    "fitness_app": _p(
        "Fitness app account",
        365,
        "full_name email",
        "date_of_birth gender phone_number precise_location blood_group",
        [
            "Creating your fitness app account",
            "Tracking workouts and step count",
            "Personalised exercise plan",
            "Gym membership registration",
            "Recording your running activity",
            "Diet and workout recommendations",
            "Yoga class subscription",
            "Fitness goal tracking",
        ],
        [
            "Helping you stay in shape with daily routines",
            "Logging your jogs and cycling sessions",
            "Membership sign-up at the health club",
        ],
    ),
    "customer_support": _p(
        "Customer support",
        30,
        "full_name email phone_number",
        "purchase_history delivery_address",
        [
            "Resolving your customer support ticket",
            "Handling a complaint about your order",
            "Responding to your service request",
            "Helpdesk assistance for a product issue",
            "Processing a refund request",
            "Answering your query through chat support",
            "Troubleshooting a problem with your account",
            "Following up on a grievance you raised",
        ],
        [
            "Sorting out the issue you reported to us",
            "Our agent will get back to you about the faulty item",
            "Looking into the trouble you had with our service",
        ],
    ),
    "age_verification": _p(
        "Age verification",
        7,
        "date_of_birth",
        "full_name photo aadhaar_number driving_licence",
        [
            "Verifying that you are above 18",
            "Age verification before account creation",
            "Confirming you are an adult",
            "Checking minimum age for an online game",
            "Age check for restricted content",
            "Proof of age for purchase",
            "Confirming eligibility by age",
            "Age gate verification",
        ],
        [
            "Making sure you are old enough to use this",
            "Establishing that the user is not a minor",
            "Checking you have reached the legal age",
        ],
    ),
}


def normalise_field(name: str) -> str:
    """'Bank Statement ' -> 'bank_statement'"""
    return "_".join(str(name).strip().lower().replace("-", " ").replace("/", " ").split())


def field_info(name: str) -> dict:
    """Taxonomy entry for a field. Unknown fields borrow the group of the closest
    known field (by shared name tokens) and are marked as unrecognised."""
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
    return {
        "field": key,
        "label": key.replace("_", " ").capitalize(),
        "group": group,
        "sensitivity": sensitivity,
        "recognised": False,
    }


def rule_verdict(category: str, field: str):
    """'necessary' | 'optional' | 'not_needed', or None if the rules do not cover it."""
    purpose = PURPOSES.get(category)
    key = normalise_field(field)
    if purpose is None or key not in FIELDS:
        return None
    if key in purpose["necessary"]:
        return "necessary"
    if key in purpose["optional"]:
        return "optional"
    return "not_needed"


def _validate():
    for category, purpose in PURPOSES.items():
        for name in purpose["necessary"] | purpose["optional"]:
            assert name in FIELDS, f"{category}: unknown field {name}"
        assert not (purpose["necessary"] & purpose["optional"]), f"{category}: field in both lists"


_validate()
