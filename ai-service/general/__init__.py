"""General-purpose over-collection detector (the project's original module).

Covers 20 everyday purposes outside hospitals: job screening, loans, KYC, e-commerce
delivery, ride hailing, marketing newsletters and so on. The hospital detector in the
parent folder handles hospital requests; detector.py routes each request to one of them.

    python -m general.train              retrain from general/data/consent_requests.csv
    python -m general.generate_dataset   rebuild that CSV
"""
