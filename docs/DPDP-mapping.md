# Mapping to India's DPDP Act, 2023 and DPDP Rules, 2025

This table shows which legal idea each feature of the prototype demonstrates. It is a
student's mapping, not legal advice. On 14 November 2026 the provisions on consent
(s.6), erasure (s.8(7)), Consent Managers (Rule 4, First Schedule) and the commencement
dates were checked against secondary sources (law-firm summaries and annotated copies of
the text). The other section and rule numbers are from the author's own reading. Confirm
every number against the official Gazette text before you cite it in a report.

Vocabulary: the **Data Principal** is the user, the **Data Fiduciary** is the organisation.

## Feature-by-feature

| Feature in this project | Where it lives | Provision it demonstrates |
|---|---|---|
| Organisation must state the data items, the purpose and the period in every request | `requestConsent` | Act s.5 (notice of the personal data and the purpose) and Rule 3 (notice in clear, plain language with an itemised description of the data and the purpose) |
| Consent recorded only by the user's own signed transaction | `grantConsent`, wallet signature | Act s.6(1): consent must be free, specific, informed, unconditional and unambiguous, with a clear affirmative action |
| AI flags data the purpose does not need; user can grant fewer items | AI service, `approvedFields` subset check | Act s.6(1): consent is limited to such personal data as is necessary for the specified purpose. The Act's own illustration is a telemedicine app asking for the phone contact list |
| Consent is tied to one organisation and one stated purpose | `checkConsent(id, organisation)` | Act s.4 and s.6(1): processing only for the specified, lawful purpose consented to |
| Revoke at any time, in one click, same place where consent was given | `revokeConsent`, user dashboard | Act s.6(4): right to withdraw at any time, with ease comparable to giving consent |
| Gateway stops releasing data the moment consent is revoked | gateway `/access` | Act s.6(6): the Data Fiduciary must cease processing after withdrawal |
| Data keys destroyed after revocation or expiry | gateway sweep (crypto-shredding) | Act s.8(7): erase personal data on withdrawal of consent, or when the purpose is no longer served, unless a law requires retention |
| Access period with automatic expiry | `expiresAt`, `isConsentValid` | Act s.8(7) and Rule 8 (retention only as long as the purpose requires). The fixed period is this project's own design choice: the Act does not require every consent to carry an expiry date |
| One place to give, review, manage and withdraw consent across organisations | user dashboard | Act s.6(7): a Data Principal may do these through a Consent Manager |
| Tamper-evident record of every request, grant, rejection, withdrawal and release | events + `AuditEntry` hash chain | Act s.6(10): the Data Fiduciary must be able to prove that notice was given and consent obtained. Rules, First Schedule Part B: a Consent Manager keeps records of consents given, denied or withdrawn, the notices, and the sharing of data, for at least seven years |
| Hash of the AI report stored with the consent | `aiReportHash` | Supports "informed" consent under s.6(1): later proof of what the user was told |
| Personal data encrypted (AES-256-GCM); only consent metadata on-chain; access logged | gateway | Act s.8(5) and Rule 6: reasonable security safeguards such as encryption, access control and logs |
| User can see who received what, and when | audit view, access log | Act s.11: right to a summary of the data processed and the identities of those it was shared with |

## What the prototype does not cover

- **Registration as a Consent Manager.** Under Rule 4 and the First Schedule, a Consent
  Manager must be a company incorporated in India with a net worth of at least ₹2 crore,
  registered with the Data Protection Board. A student prototype cannot meet this.
- **Consent Manager must not be able to read the data.** The First Schedule requires the
  Consent Manager to ensure the personal data it routes is not readable by it. In this
  prototype the gateway decrypts the data to release it, so the design falls short of
  that requirement. Encrypting in the browser to the organisation's key would fix it.
- **Notices in English or a language listed in the Eighth Schedule to the Constitution**, grievance redressal contacts (s.13),
  breach intimation (s.8(6), Rule 7), children's data (s.9, Rule 10), correction requests
  (s.12) and nomination (s.14).
- **Legitimate uses without consent** (s.7). The ledger models consent only.
- **Withdrawal and data already released.** After revocation the prototype blocks further
  release and destroys its own key. It cannot make an organisation erase a copy it has
  already downloaded; under s.8(7) that duty sits with the organisation.

## Commencement dates (why the timing matters)

The Rules were notified in November 2025 and come into force in three steps:

| When | What |
|---|---|
| On publication (13 November 2025; some sources count 14 November) | Rules 1, 2 and 17 to 21: definitions and the Data Protection Board |
| One year later, 13 November 2026 | Rule 4 with the First Schedule, and Act s.6(9) and s.27(1)(d): registration and supervision of Consent Managers |
| Eighteen months later, 13 May 2027 | Rules 3, 5 to 16, 22 and 23, and the rest of the Act's substantive duties, including notice, consent, withdrawal, security safeguards and erasure |

So the Consent Manager registration framework has just opened as this project starts,
while the duties this prototype models for organisations (s.6(1), s.6(4), s.6(6), s.8(7))
become enforceable in May 2027.

## Sources

- Digital Personal Data Protection Act, 2023 (No. 22 of 2023), official text: https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf
- Digital Personal Data Protection Rules, 2025, G.S.R. 846(E), Gazette: https://egazette.gov.in/WriteReadData/2025/267650.pdf
- PIB backgrounder, "DPDP Rules, 2025 Notified": https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc20251117695301.pdf
- Mondaq, "Building the Consent Layer: Consent Managers under the DPDP Rules, 2025": https://www.mondaq.com/india/data-protection/1832140/building-the-consent-layer-consent-managers-under-the-dpdp-rules-2025
- Fox Mandal, "India's new digital privacy law: the DPDP Act and Rules explained": https://foxmandal.in/indias-new-digital-privacy-law-the-dpdp-act-and-rules-explained/
- The Leaflet, "India's new DPDP Rules, 2025: a detailed reading": https://theleaflet.in/amp/story/explainer/indias-new-digital-personal-data-protection-rules-2025-a-detailed-reading
- Prime Legal, "Consent is Not Final: Consent Managers and the Right to Withdraw": https://blog.primelegal.in/?p=61104
