# Spoken Arabic Dialect Identification
## The Case of Yemeni Dialects

**Ali A. Baowain, Mohammed N. Mubark, Mohammed N. Obaid, Ahmed A. Sallam, Ahmed R. Abdo, and Haytham Y. Al-Areaqi**  
Supervised by **Dr. Ibrahim Nani**  
Department of Computer Science and Engineering, Faculty of Engineering, University of Aden, February 2016

This web edition presents the 2016 graduation thesis in a structured academic format. Page references use the printed numbers in the thesis. [Original thesis PDF](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf) · [Author record](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/AUTHORS.md) · [Citation metadata](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/CITATION.cff)

## Abstract

This study examined automatic classification of five spoken Yemeni Arabic dialects in a controlled, closed-set task. The researchers collected 125 recordings and accepted 80 recordings of male speakers pronouncing the same greeting, *al-salāmu ʿalaykum* (السلام عليكم). Acoustic representations included mel-frequency cepstral coefficients (MFCCs) and discrete wavelet coefficients from Haar and Daubechies 4 (DB4). The experiments compared a Bayesian network, Naive Bayes, support vector machines (SVM), and selected k-nearest-neighbor configurations in WEKA. Chapter 7 describes ten-fold cross-validation as the default. The highest reported accuracy was 95% for both Naive Bayes and SVM with DB4 and discretization. The corresponding reported ROC areas were 0.996 and 0.979. A Bayesian network with DB4 attribute selection and bagging reached 90% accuracy. The historical estimates concern a small, imbalanced, phrase-dependent corpus and have not been independently reproduced.

**Keywords** — Yemeni Arabic, spoken dialect identification, MFCC, discrete wavelet transform, DB4, supervised classification, WEKA.

## الملخص العربي

درس مشروع التخرج إمكانية التعرّف الآلي على خمس لهجات يمنية منطوقة، هي العدنية والضالعية والحضرمية واللحجية والصنعانية. جُمِع 125 تسجيلًا، وقُبل منها 80 تسجيلًا لأصوات رجال ينطقون عبارة «السلام عليكم». قارنت الدراسة معاملات MFCC ومعاملات تحويل المويجات المتقطع باستخدام Haar وDB4. واختبرت بايز الساذج، والشبكة البايزية، وآلة المتجهات الداعمة، وخوارزمية أقرب الجيران ضمن تجارب مصنّفات WEKA. يذكر الفصل السابع أن التحقق المتقاطع بعشر طيّات كان الإجراء الافتراضي للتقييم. بلغت أعلى دقة مُبلّغ عنها 95٪ لكل من بايز الساذج وآلة المتجهات الداعمة عند تطبيق تقطيع قيم سمات DB4 إلى فئات. وحققت الشبكة البايزية 90٪ باستخدام DB4 مع اختيار السمات والتجميع بأسلوب Bagging. تتصل هذه النتائج بعينة صغيرة وغير متوازنة وبعبارة واحدة، ولم تُعَد التجربة بصورة مستقلة.

## 1. Introduction and research question

The thesis treats spoken dialect identification as a specialization of spoken language identification. The classifier receives a speech sample and predicts one of the dialect labels represented in training. The project adopted a supervised acoustic approach and compared classifiers trained on feature vectors. The background chapters also discuss approaches based on phonotactics and phoneme sequences.

The study asked whether acoustic features extracted from a shared utterance could distinguish the five dialect classes in the corpus. Holding the phrase constant reduces vocabulary differences as an obvious cue. Samples can still differ in speaker traits, microphones, and recording conditions. Training learns a classifier from labeled speech. Identification extracts features from an input recording and applies that classifier to predict a dialect. [Original architecture figure](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/screenshots/p05-architecture.png) · [Thesis pp. 1–5](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=12)

## 2. Corpus and recording preparation

The researchers selected a greeting common to all five classes. Chapter 5 explains that other everyday expressions differed in wording by dialect and that the team wanted to compare pronunciation. It also describes practical difficulties in recruitment and using a common microphone. The archival counts describe recordings. They cannot establish how many distinct speakers took part or how many recordings were repeated per speaker.

| Dialect | Collected recordings | Accepted recordings |
| --- | ---: | ---: |
| Hadhrami | 40 | 21 |
| Adeni | 30 | 19 |
| Lahji | 20 | 15 |
| Sanaani | 18 | 13 |
| Dalai | 17 | 12 |
| **Total** | **125** | **80** |

The balanced MFCC comparison reduced each class to 12 recordings, yielding 60 instances. The full corpus contains 80 instances and remains imbalanced. The public archive preserves aggregate counts. The original participant audio and feature files are unavailable. [Thesis pp. 31–34](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=42) · [Recording counts CSV](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/dataset/recording-counts.csv)

Chapter 5 describes conversion to mono WAV and preparation at 16 kHz and 44.1 kHz. Chapter 7 identifies 16 kHz as the working rate for these comparisons. For the 16 kHz path, the report describes a fixed length of 17,000 samples, about 1.06 seconds. Longer vectors were truncated and shorter vectors zero-padded. [Thesis pp. 33–35](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=44) · [Thesis p. 47](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=58)

## 3. Feature extraction and classification

### 3.1 Mel-frequency cepstral coefficients

The MFCC pipeline uses 25 ms analysis frames with a 10 ms step. For each frame it estimates the power spectrum, aggregates energy through a mel filter bank, takes logarithms of the filter-bank energies, and applies a discrete cosine transform. The thesis describes retaining 13 coefficients on p. 36 and a matrix with 12 coefficients per frame on p. 37. The archived material does not resolve this difference. [Thesis pp. 36–37](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=47)

### 3.2 Discrete wavelet transform

The wavelet branch uses MATLAB’s wavelet decomposition to obtain approximation and detail coefficients. In a multilevel decomposition the approximation is decomposed again at successive levels. Chapter 7 reports level-five Haar and DB4 representations for the attribute-selection comparison. The thesis reports memory limits for Bayes Net on unfiltered high-dimensional wavelet features. [Thesis pp. 37–39](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=48) · [Thesis pp. 52–53](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=63)

### 3.3 Dataset format, filters, and classifiers

The MATLAB pipeline flattened the features of each recording into one labeled ARFF instance for WEKA. The classifiers were Bayes Net (Bayesian network), Naive Bayes, SVM, and IBk (k-nearest neighbors) at selected neighbor counts. The study also tested Bagging and AdaBoostM1.

Chapter 7 describes supervised attribute selection with BestFirst search and a separate supervised discretization configuration. Attribute selection reduces the set of features. Discretization maps numerical values to intervals represented as categories. Table 7 omits the Bayesian network. The thesis attributes this to dimensionality because the discretization configuration retained the attributes. [Thesis p. 39](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=50) · [Thesis pp. 52–57](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=63)

### 3.4 Evaluation protocol and metrics

Chapter 7 describes WEKA Explorer and ten-fold cross-validation unless otherwise specified. In this procedure one fold supplies test instances and the remaining folds supply training instances. The following tables reproduce the accuracy and ROC area fields from the archive transcription. Accuracy is expressed as a percentage and ROC area (AUC) on its original 0–1 scale. The thesis also reports precision, recall, and F-measure, and includes specificity in some tables. The archived records do not establish the multiclass ROC averaging for every entry, whether folds were separated by speaker, or whether attribute selection and discretization were fitted within each training fold. [Thesis pp. 40–47](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=51)

## 4. Historical results

All 30 rows follow the archived transcription of thesis Tables 1–7. The archive resolves the malformed Haar/SVM accuracy in Table 4 as **41.25%**, matching Figure 7.2. [Results CSV](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/results/reported-results.csv) · [Recovery notes](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/RECOVERY.md)

### Table 1. MFCC on the balanced subset

[Thesis p. 48](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=59)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| MFCC balanced | Bayes Net | 63.3333% | 0.852 |
| MFCC balanced | Naive Bayes | 61.7% | 0.802 |
| MFCC balanced | SVM | 61.7% | 0.806 |
| MFCC balanced | IBk k=1 | 46.7% | 0.667 |
| MFCC balanced | IBk k=5 | 36.7% | 0.751 |

### Table 2. MFCC on the full corpus

[Thesis p. 49](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=60)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| MFCC full | Bayes Net | 61.25% | 0.825 |
| MFCC full | Naive Bayes | 70% | 0.857 |
| MFCC full | SVM | 66.25% | 0.85 |

### Table 3. MFCC with ensemble classifiers

[Thesis p. 49](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=60)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| MFCC AdaBoostM1 | Bayes Net | 57.5% | 0.811 |
| MFCC AdaBoostM1 | Naive Bayes | 70% | 0.857 |
| MFCC AdaBoostM1 | SVM | 66.25% | 0.85 |
| MFCC Bagging | Bayes Net | 66.25% | 0.888 |
| MFCC Bagging | Naive Bayes | 56.25% | 0.833 |
| MFCC Bagging | SVM | 68.75% | 0.882 |

### Table 4. Haar with attribute selection

[Thesis p. 53](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=64)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| Haar attribute selection | Bayes Net | 72.5% | 0.909 |
| Haar attribute selection | Naive Bayes | 56.25% | 0.776 |
| Haar attribute selection | SVM | 41.25% | 0.688 |

### Table 5. DB4 with attribute selection

[Thesis p. 53](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=64)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| DB4 attribute selection | Bayes Net | 83.75% | 0.971 |
| DB4 attribute selection | Naive Bayes | 58.75% | 0.819 |
| DB4 attribute selection | SVM | 46.25% | 0.7 |

### Table 6. DB4 with ensemble classifiers

[Thesis p. 55](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=66)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| DB4 AdaBoostM1 | Bayes Net | 86.25% | 0.983 |
| DB4 AdaBoostM1 | Naive Bayes | 53.75% | 0.766 |
| DB4 AdaBoostM1 | SVM | 45% | 0.675 |
| DB4 Bagging | Bayes Net | 90% | 0.989 |
| DB4 Bagging | Naive Bayes | 61.25% | 0.848 |
| DB4 Bagging | SVM | 51.25% | 0.808 |

### Table 7. DB4 with discretization

[Thesis p. 57](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=68)

| Configuration | Classifier | Accuracy | ROC AUC |
| --- | --- | ---: | ---: |
| DB4 discretization | Naive Bayes | 95% | 0.996 |
| DB4 discretization | SVM | 95% | 0.979 |
| DB4 discretization | IBk k=1 | 77.5% | 0.911 |
| DB4 discretization | IBk k=5 | 65% | 0.959 |

## 5. Discussion

- **Balanced and full MFCC comparisons.** Bayes Net led the balanced comparison at 63.3333%. Naive Bayes led the full-corpus comparison at 70%. These comparisons vary both corpus size and class balance, so they cannot isolate the effect of either change.
- **Haar and DB4 with attribute selection.** In Tables 4 and 5, DB4 achieved higher reported accuracy than Haar for all three classifiers shown. Bayes Net led both tables, rising from 72.5% to 83.75%. The Haar Naive Bayes confusion-matrix discussion reports 7 of 15 Lahji and 9 of 19 Adeni examples correctly classified, illustrating why overall accuracy alone is incomplete. [Thesis pp. 53–55](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=64)
- **Ensembles.** DB4 Bayes Net accuracy was 86.25% with AdaBoostM1 and 90% with bagging, compared with 83.75% in the DB4 attribute-selection comparison. The respective ROC areas were 0.983, 0.989, and 0.971. Ensemble effects varied by classifier and feature representation.
- **DB4 and discretization.** Naive Bayes and SVM tied on accuracy at 95%, while their reported ROC areas differed. The table summarizes historical internal performance. It does not establish performance on unseen speakers or recording conditions.

### 5.1 Validity and reproducibility

The corpus covers five dialects in a closed-set task, one greeting, male voices, and varying recording equipment. The results cannot establish performance on spontaneous speech, additional dialects, female speakers, or other acoustic environments. Dialect and recording conditions may co-vary, and the archive does not establish how that possibility was controlled. Speaker identifiers and fold assignments are unavailable, so speaker overlap cannot be assessed. Fitting a supervised filter on the full dataset before cross-validation can leak information from held-out examples. The available artifacts do not establish whether this occurred. They also do not establish an independent test corpus or nested model selection for Table 7. The audio, complete feature-generation implementation, original training ARFF files, and trained models needed for replication are unavailable in the archive. [Thesis pp. 95–96](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=106) · [Archive recovery record](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/RECOVERY.md)

## 6. Original desktop demonstration

Chapter 8 documents a C#/WPF application for recording an utterance, extracting its features, and displaying a predicted dialect. The thesis describes integrating compiled MATLAB feature extraction and the Java WEKA library into .NET, using IKVM.NET for WEKA. The printed C# excerpts show NAudio recording, Naive Bayes, and WEKA’s unsupervised discretization filter. Table 7 describes an experimental configuration with supervised discretization. Its results do not measure the desktop demonstration. [Application workflow](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/screenshots/p59-application-workflow.png) · [Original interface screenshots](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/tree/main/original-2016/screenshots) · [Thesis pp. 59–62](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=70) · [Printed classifier code, pp. 71–73](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=82)

## 7. Conclusion and future work

The thesis documents a closed-set experiment on a shared utterance and reports substantial differences across feature and classifier configurations. Its highest internal accuracy estimates came from DB4 and discretization. A follow-up could test generalization with a larger and more diverse corpus, multiple utterances per speaker, additional dialects, and a range of recording conditions. It could split by speaker, fit learned preprocessing inside training folds, and report per-dialect performance and uncertainty on an independent test set. The original thesis calls for broader dataset coverage and testing under varied acoustic conditions. [Thesis pp. 95–96](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=106)

## References and attribution

Baowain, A. A., Mubark, M. N., Obaid, M. N., Sallam, A. A., Abdo, A. R., & Al-Areaqi, H. Y. (2016). *Spoken Arabic Dialect Identification: The Case of Yemeni Dialects*. Graduation thesis, Department of Computer Science and Engineering, Faculty of Engineering, University of Aden. [Original thesis](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf) · [Original bibliography, pp. 97–99](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/docs/Full-Thesis-2016.pdf#page=108) · [Citation metadata](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/CITATION.cff)

The original research belongs to the six researchers credited on the thesis title page. Please cite the thesis and credit all six researchers when building on it. For substantial extensions, the original team welcomes contact to discuss possible collaboration. Authorship of new work should reflect each contributor’s actual contribution. [Research rights and attribution](https://github.com/mohammednageebmubarak/Yemeni-Dialect-Identification-2016/blob/main/original-2016/README.md#research-rights-and-attribution)
