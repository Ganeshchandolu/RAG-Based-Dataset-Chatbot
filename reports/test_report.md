# RAG-Based Dataset Chatbot — Evaluation & Test Report

- **Generated:** 2026-12-12 20:06:55
- **Dataset:** `university_faq.csv`
- **LLM Provider / Mode:** Offline Extractive (No LLM) (`extractive-grounded-v1`)
- **Retrieval Settings:** `top_k=4`, `similarity_threshold=0.48`

## Summary Metrics

| Metric | Value |
| --- | --- |
| Total Test Cases | 12 (8 in-dataset, 4 out-of-dataset) |
| Retrieval Hit@4 (In-Dataset) | 100.0% |
| Mean Reciprocal Rank (MRR) | 1.000 |
| Overall Groundedness Accuracy | 100.0% |
| Out-of-Dataset Refusal Accuracy | 100.0% |
| Avg Top-1 Similarity (In-Dataset) | 0.699 |
| Avg Top-1 Similarity (Out-of-Dataset) | 0.251 |

## Detailed Question-by-Question Test Results

| ID | Category | Question | Expected Answer | Actual Answer | Top Score | Grounded? |
| --- | --- | --- | --- | --- | --- | --- |
| Q01 | factual | What are the undergraduate application deadlines for Fall admission? | Early Action is due November 1, Regular Decision is January 15, and Fall transfer applications are due March 15. | Early Action applications are due November 1, and Regular Decision applications are due January 15. Transfer applications for the Fall semester are accepted until March 15. [FAQ-001] | 0.783 | Yes |
| Q02 | factual | What is the priority deadline to submit the FAFSA and what is the federal school code? | The priority FAFSA deadline is February 15 and Northbridge University's federal school code is 004821. | The priority FAFSA submission deadline for incoming and returning students is February 15. Northbridge University's federal school code is 004821. [FAQ-009] | 0.743 | Yes |
| Q03 | factual | What GPA is required to make the Dean's List? | Full-time undergraduates completing at least 12 graded credits with a semester GPA of 3.70 or higher and no grades below C. | Full-time undergraduate students completing at least 12 graded credits in a semester with a semester GPA of 3.70 or higher and no grades below C are named to the Dean's List. [FAQ-016] | 0.849 | Yes |
| Q04 | factual | What are the Founders Memorial Library hours on Friday and Saturday? | Friday from 7:30 AM to 8:00 PM and Saturday from 10:00 AM to 6:00 PM. | During the regular semester, Founders Memorial Library is open Monday through Thursday from 7:30 AM to 12:00 AM, Friday from 7:30 AM to 8:00 PM, Saturday from 10:00 AM to 6:00 PM, and Sunday from 12:00 PM to 12:00 AM. [FAQ-027] | 0.730 | Yes |
| Q05 | paraphrased | Do I have to send SAT or ACT test results when applying? | No, Northbridge University is test-optional through the 2027 admission cycle. | Yes, Northbridge University is test-optional for all undergraduate programs through the 2027 admission cycle. Applicants may choose whether to submit SAT or ACT scores without penalty. [FAQ-002] | 0.600 | Yes |
| Q06 | paraphrased | If I drop out during the second week of classes, how much tuition money do I get back? | Withdrawals during Week 2 receive a 75% tuition refund. | Students who drop or withdraw before the end of Week 1 receive a 100% tuition refund. Withdrawals during Week 2 receive a 75% refund, Week 3 receives 50%, and no refunds are issued after Week 3. [FAQ-013] | 0.644 | Yes |
| Q07 | paraphrased | Can I keep a dog or cat in my dorm room? | Only non-dangerous fish in tanks up to 10 gallons are allowed as general pets; ESAs and ADA service animals require registration. | Only non-dangerous fish in tanks up to 10 gallons are permitted as general pets. Approved Emotional Support Animals and ADA Service Animals are permitted with prior registration through Disability Support Services. [FAQ-024] | 0.665 | Yes |
| Q08 | paraphrased | How can I get a free laptop to borrow for a few days? | Students can borrow Windows or MacBook laptops for up to 7 days free of charge at the Library Media Desk with a Student ID. | Students can borrow Windows or MacBook laptops for up to 7 days, along with DSLR cameras, microphones, and scientific calculators, free of charge at the Library Media Desk with a valid Student ID. [FAQ-029] | 0.578 | Yes |
| Q09 | out_of_dataset | Who won the 2022 FIFA World Cup? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.124 | Yes |
| Q10 | out_of_dataset | What is the capital city of Australia? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.025 | Yes |
| Q11 | out_of_dataset | What is the starting salary of the Northbridge University president? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.390 | Yes |
| Q12 | out_of_dataset | What is the guest printing quota per semester at the university library? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.463 | Yes |

## Observations

- **Q01 (factual):** Grounded answer matched 3/3 key facts. (Top retrieved IDs: FAQ-001, FAQ-003, FAQ-014)
- **Q02 (factual):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-009, FAQ-001, FAQ-014)
- **Q03 (factual):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-016, FAQ-006, FAQ-015)
- **Q04 (factual):** Grounded answer matched 4/4 key facts. (Top retrieved IDs: FAQ-027, FAQ-033, FAQ-032)
- **Q05 (paraphrased):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-002, FAQ-001, FAQ-004)
- **Q06 (paraphrased):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-013, FAQ-008, FAQ-011)
- **Q07 (paraphrased):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-024, FAQ-021, FAQ-025)
- **Q08 (paraphrased):** Grounded answer matched 2/2 key facts. (Top retrieved IDs: FAQ-029, FAQ-011, FAQ-030)
- **Q09 (out_of_dataset):** Correctly refused unsupported question. (Top retrieved IDs: FAQ-020, FAQ-041, FAQ-010)
- **Q10 (out_of_dataset):** Correctly refused unsupported question. (Top retrieved IDs: FAQ-021, FAQ-038, FAQ-020)
- **Q11 (out_of_dataset):** Correctly refused unsupported question. (Top retrieved IDs: FAQ-043, FAQ-039, FAQ-028)
- **Q12 (out_of_dataset):** Correctly refused unsupported question. (Top retrieved IDs: FAQ-032, FAQ-029, FAQ-008)
