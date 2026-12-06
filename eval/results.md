# Retrieval evaluation

Document: `Offline_Timetable_Chatbot_Data_Training_Guide.pdf` · 20 answerable + 5 unanswerable questions · k = 4 · relevance threshold = 0.30

| Configuration | Hit@4 | MRR | False rejects | Correct rejects |
|---|---|---|---|---|
| hashing + vector | 75% | 0.58 | 40% | 80% |
| hashing + hybrid | 95% | 0.74 | 40% | 80% |
| huggingface + vector | 90% | 0.80 | 5% | 100% |
| huggingface + hybrid | 100% | 0.86 | 10% | 100% |

- **Hit@4**: share of answerable questions where a chunk from the expected page was retrieved
- **MRR**: mean reciprocal rank of the first correct chunk (1.0 = always ranked first)
- **False rejects**: answerable questions wrongly answered with "not found" (lower is better)
- **Correct rejects**: unanswerable questions correctly answered with "not found" (higher is better)

## hashing + vector

| Question | Expected | Retrieved pages | Rank | Best relevance |
|---|---|---|---|---|
| what is intent | 4 | 8, 10, 8, 6 | - | 0.29 |
| which classifier is used as a baseline | 9 | 9, 2, 4, 2 | 1 | 0.26 |
| how many examples per intent are needed for an improved baseline | 6 | 6, 8, 9, 10 | 1 | 0.38 |
| what columns should timetable.csv have | 2 | 10, 3, 10, 1 | - | 0.23 |
| what is aliases.json used for | 2, 6, 7 | 8, 10, 2, 6 | 3 | 0.23 |
| how should the data be split into training validation and test sets | 6 | 6, 2, 2, 10 | 1 | 0.34 |
| which time format should the timetable use | 2 | 2, 3, 1, 2 | 1 | 0.40 |
| what is the purpose of evaluation_questions.csv | 2, 8 | 10, 10, 8, 2 | 3 | 0.36 |
| which metrics should be reported for the classifier | 9 | 4, 8, 4, 6 | - | 0.30 |
| what should the chatbot do when a question is unclear | 9 | 8, 9, 2, 4 | 2 | 0.36 |
| what files and reports should interns submit | 10 | 10, 6, 6, 10 | 1 | 0.28 |
| which intent label finds the teacher for a subject | 4 | 4, 4, 4, 2 | 1 | 0.50 |
| why should test questions be kept out of the training data | 6, 8 | 2, 8, 6, 8 | 2 | 0.34 |
| how do we avoid leakage between training and testing | 6 | 6, 2, 6, 8 | 1 | 0.28 |
| what does TF-IDF do in this project | 9 | 1, 5, 2, 8 | - | 0.23 |
| which file is the source of truth for the schedule | 2 | 4, 2, 8, 2 | 2 | 0.36 |
| what is the out_of_scope intent for | 4 | 8, 4, 6, 10 | 2 | 0.38 |
| how many out of scope examples should we collect | 6 | 6, 8, 5, 8 | 1 | 0.30 |
| what does LinearSVC predict | 9 | 1, 10, 10, 2 | - | 0.20 |
| which database stores the timetable | 2, 3 | 3, 7, 2, 4 | 1 | 0.38 |
| who won the cricket world cup | none | 4, 9, 4, 8 | - | 0.27 |
| what is the capital of France | none | 4, 4, 8, 6 | - | 0.35 |
| how do I bake a chocolate cake | none | 6, 6, 2, 10 | - | 0.24 |
| what salary do the interns get | none | 4, 1, 8, 2 | - | 0.27 |
| how do I deploy the chatbot on AWS | none | 3, 4, 6, 1 | - | 0.29 |

## hashing + hybrid

| Question | Expected | Retrieved pages | Rank | Best relevance |
|---|---|---|---|---|
| what is intent | 4 | 10, 8, 4, 4 | 3 | 0.22 |
| which classifier is used as a baseline | 9 | 9, 2, 2, 1 | 1 | 0.26 |
| how many examples per intent are needed for an improved baseline | 6 | 6, 9, 10, 4 | 1 | 0.38 |
| what columns should timetable.csv have | 2 | 10, 10, 3, 8 | - | 0.23 |
| what is aliases.json used for | 2, 6, 7 | 2, 10, 6, 8 | 1 | 0.23 |
| how should the data be split into training validation and test sets | 6 | 6, 6, 10, 2 | 1 | 0.34 |
| which time format should the timetable use | 2 | 2, 1, 3, 10 | 1 | 0.40 |
| what is the purpose of evaluation_questions.csv | 2, 8 | 2, 8, 4, 10 | 1 | 0.32 |
| which metrics should be reported for the classifier | 9 | 4, 1, 9, 3 | 3 | 0.30 |
| what should the chatbot do when a question is unclear | 9 | 9, 8, 4, 10 | 1 | 0.36 |
| what files and reports should interns submit | 10 | 10, 10, 6, 6 | 1 | 0.28 |
| which intent label finds the teacher for a subject | 4 | 4, 4, 4, 8 | 1 | 0.50 |
| why should test questions be kept out of the training data | 6, 8 | 8, 6, 2, 8 | 1 | 0.33 |
| how do we avoid leakage between training and testing | 6 | 6, 2, 6, 1 | 1 | 0.28 |
| what does TF-IDF do in this project | 9 | 1, 8, 9, 6 | 3 | 0.23 |
| which file is the source of truth for the schedule | 2 | 4, 2, 2, 8 | 2 | 0.36 |
| what is the out_of_scope intent for | 4 | 8, 4, 6, 4 | 2 | 0.38 |
| how many out of scope examples should we collect | 6 | 6, 5, 8, 10 | 1 | 0.30 |
| what does LinearSVC predict | 9 | 1, 9, 4, 10 | 2 | 0.20 |
| which database stores the timetable | 2, 3 | 4, 1, 2, 7 | 3 | 0.32 |
| who won the cricket world cup | none | 4, 4, 4, 8 | - | 0.27 |
| what is the capital of France | none | 4, 4, 8, 4 | - | 0.35 |
| how do I bake a chocolate cake | none | 6, 4, 10, 6 | - | 0.24 |
| what salary do the interns get | none | 1, 4, 4, 8 | - | 0.27 |
| how do I deploy the chatbot on AWS | none | 4, 6, 1, 4 | - | 0.27 |

## huggingface + vector

| Question | Expected | Retrieved pages | Rank | Best relevance |
|---|---|---|---|---|
| what is intent | 4 | 8, 4, 10, 7 | 2 | 0.46 |
| which classifier is used as a baseline | 9 | 9, 2, 4, 2 | 1 | 0.34 |
| how many examples per intent are needed for an improved baseline | 6 | 8, 6, 6, 9 | 2 | 0.52 |
| what columns should timetable.csv have | 2 | 2, 2, 3, 2 | 1 | 0.73 |
| what is aliases.json used for | 2, 6, 7 | 7, 6, 6, 10 | 1 | 0.40 |
| how should the data be split into training validation and test sets | 6 | 6, 2, 6, 2 | 1 | 0.51 |
| which time format should the timetable use | 2 | 2, 2, 2, 3 | 1 | 0.61 |
| what is the purpose of evaluation_questions.csv | 2, 8 | 10, 2, 2, 8 | 2 | 0.43 |
| which metrics should be reported for the classifier | 9 | 10, 2, 6, 10 | - | 0.31 |
| what should the chatbot do when a question is unclear | 9 | 9, 10, 8, 1 | 1 | 0.46 |
| what files and reports should interns submit | 10 | 10, 10, 8, 8 | 1 | 0.52 |
| which intent label finds the teacher for a subject | 4 | 4, 8, 7, 4 | 1 | 0.56 |
| why should test questions be kept out of the training data | 6, 8 | 2, 6, 2, 1 | 2 | 0.53 |
| how do we avoid leakage between training and testing | 6 | 6, 2, 9, 8 | 1 | 0.43 |
| what does TF-IDF do in this project | 9 | 9, 6, 1, 6 | 1 | 0.38 |
| which file is the source of truth for the schedule | 2 | 2, 2, 3, 8 | 1 | 0.45 |
| what is the out_of_scope intent for | 4 | 5, 6, 7, 9 | - | 0.26 |
| how many out of scope examples should we collect | 6 | 6, 6, 4, 8 | 1 | 0.42 |
| what does LinearSVC predict | 9 | 9, 10, 10, 2 | 1 | 0.31 |
| which database stores the timetable | 2, 3 | 3, 2, 2, 2 | 1 | 0.63 |
| who won the cricket world cup | none | 5, 4, 6, 2 | - | 0.25 |
| what is the capital of France | none | 4, 9, 4, 6 | - | 0.06 |
| how do I bake a chocolate cake | none | 8, 10, 4, 6 | - | 0.13 |
| what salary do the interns get | none | 8, 10, 1, 4 | - | 0.26 |
| how do I deploy the chatbot on AWS | none | 6, 5, 3, 2 | - | 0.28 |

## huggingface + hybrid

| Question | Expected | Retrieved pages | Rank | Best relevance |
|---|---|---|---|---|
| what is intent | 4 | 4, 9, 4, 2 | 1 | 0.32 |
| which classifier is used as a baseline | 9 | 9, 2, 4, 1 | 1 | 0.34 |
| how many examples per intent are needed for an improved baseline | 6 | 6, 6, 9, 9 | 1 | 0.51 |
| what columns should timetable.csv have | 2 | 10, 2, 3, 8 | 2 | 0.73 |
| what is aliases.json used for | 2, 6, 7 | 6, 2, 10, 2 | 1 | 0.32 |
| how should the data be split into training validation and test sets | 6 | 6, 10, 2, 6 | 1 | 0.51 |
| which time format should the timetable use | 2 | 2, 2, 8, 1 | 1 | 0.61 |
| what is the purpose of evaluation_questions.csv | 2, 8 | 2, 4, 8, 2 | 1 | 0.42 |
| which metrics should be reported for the classifier | 9 | 6, 9, 2, 10 | 2 | 0.22 |
| what should the chatbot do when a question is unclear | 9 | 9, 8, 9, 6 | 1 | 0.46 |
| what files and reports should interns submit | 10 | 10, 10, 8, 4 | 1 | 0.52 |
| which intent label finds the teacher for a subject | 4 | 4, 4, 8, 4 | 1 | 0.56 |
| why should test questions be kept out of the training data | 6, 8 | 2, 6, 8, 1 | 2 | 0.53 |
| how do we avoid leakage between training and testing | 6 | 6, 2, 6, 10 | 1 | 0.43 |
| what does TF-IDF do in this project | 9 | 9, 1, 6, 2 | 1 | 0.38 |
| which file is the source of truth for the schedule | 2 | 2, 3, 2, 8 | 1 | 0.45 |
| what is the out_of_scope intent for | 4 | 8, 6, 4, 5 | 3 | 0.26 |
| how many out of scope examples should we collect | 6 | 6, 4, 8, 4 | 1 | 0.42 |
| what does LinearSVC predict | 9 | 9, 2, 10, 1 | 1 | 0.31 |
| which database stores the timetable | 2, 3 | 4, 6, 2, 1 | 3 | 0.52 |
| who won the cricket world cup | none | 5, 4, 4, 10 | - | 0.25 |
| what is the capital of France | none | 4, 9, 4, 4 | - | 0.06 |
| how do I bake a chocolate cake | none | 6, 7, 8, 4 | - | 0.13 |
| what salary do the interns get | none | 10, 8, 1, 4 | - | 0.26 |
| how do I deploy the chatbot on AWS | none | 6, 5, 1, 7 | - | 0.28 |
