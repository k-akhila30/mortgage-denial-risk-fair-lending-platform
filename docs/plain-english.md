# This project in plain English

**The problem.** When someone applies for a mortgage, a human underwriter checks the
file. Some applications are almost certain to be denied — usually because the
debt-to-income ratio (DTI: monthly debts ÷ monthly income) is too high. If the lender
only discovers that late, the applicant waits weeks for a no, and the underwriter's time
is spent in the wrong order. Worse, a file that could have been fixed (missing document,
wrong loan structure) fails for a curable reason.

**What I built.** A system that scores each new application for denial risk the moment
it arrives, using only the loan-structure facts available at intake (loan amount, income,
DTI, loan-to-value, purpose, type, term). It then routes the file to one of three human
queues: standard, an early document check, or a senior underwriter's second look. It
**never denies anyone** — it only decides who gets human attention first. If income, DTI,
or LTV is missing, it refuses to guess and sends the file to a human to complete.

**The fairness part.** Race, ethnicity, sex, and age are never given to the model. But
that alone does not prove fairness, so I audited the results by group anyway: who actually
gets denied, who my system flags for extra review, and whether the score is calibrated
for each group. The audit shows the underlying system denies Black applicants at about
1.95x the White rate in Massachusetts 2025, and my flagging follows that pattern at
1.57x — which is exactly the kind of thing a lender must watch, because extra review is
itself a burden if it does not lead to approvals.

**How well it works.** Trained on 2024, tested on 2025 (a future year it never saw):
the riskiest ~9% of applications it sends to senior review turned out to be denied
92% of the time, and reviewing the flagged 29% first would have put 78% of all eventual
denials in front of a human early.
