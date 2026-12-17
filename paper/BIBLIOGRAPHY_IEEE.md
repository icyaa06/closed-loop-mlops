# Библиография для статьи

Проверено 17 декабря 2026 года: 20 рекомендуемых основных источников и 6 дополнительных. DOI-записи сверены с Crossref; источники без DOI — с первичными страницами. Ниже подготовлена нумерованная запись в стиле IEEE; окончательные номера задаются порядком цитирования в рукописи. Полный машинный формат — `references.bib`.

## Основные источники

[1] J. Feng, S. Emerson, and N. Simon, “Approval policies for modifications to machine learning‐based software as a medical device: A study of bio‐creep,” *Biometrics*, vol. 77, no. 1, pp. 31–44, 2021. doi: [10.1111/biom.13379](https://doi.org/10.1111/biom.13379). [Источник](https://pmc.ncbi.nlm.nih.gov/articles/PMC7946712/).

Ключ: `feng2021approval`. Direct conceptual predecessor: aACP-Baseline versus aACP-Reset, Section 3. Uses prospective statistical testing; our gates use fixed-bank empirical thresholds. Final issue year 2021; first online 2020.

[2] G. Bansal, B. Nushi, E. Kamar, D. S. Weld, W. S. Lasecki, and E. Horvitz, “Updates in Human-AI Teams: Understanding and Addressing the Performance/Compatibility Tradeoff,” *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 33, no. 01, pp. 2429–2437, 2019. doi: [10.1609/aaai.v33i01.33012429](https://doi.org/10.1609/aaai.v33i01.33012429). [Источник](https://aiweb.cs.washington.edu/ai/pubs/bansal-aaai19.pdf).

Ключ: `bansal2019updates`. Compatibility/performance tradeoff; no human study in our project.

[3] M. Srivastava, B. Nushi, E. Kamar, S. Shah, and E. Horvitz, “An Empirical Analysis of Backward Compatibility in Machine Learning Systems,” *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 3272–3280, 2020. doi: [10.1145/3394486.3403379](https://doi.org/10.1145/3394486.3403379). [Источник](https://www.microsoft.com/en-us/research/publication/an-empirical-analysis-of-backward-compatibility-in-machine-learning-systems/).

Ключ: `srivastava2020empirical`. Already establishes update regression under stochasticity and noisy shifts.

[4] S. Yan, et al., “Positive-Congruent Training: Towards Regression-Free Model Updates,” *2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 14294–14303, 2021. doi: [10.1109/CVPR46437.2021.01407](https://doi.org/10.1109/CVPR46437.2021.01407). [Источник](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf).

Ключ: `yan2021positive`. Focal distillation; negative flip definition. Not implemented as an experimental baseline.

[5] F. Träuble, J. von Kügelgen, M. Kleindessner, F. Locatello, B. Schölkopf, and P. V. Gehler, “Backward-Compatible Prediction Updates: A Probabilistic Approach,” *Advances in Neural Information Processing Systems*, vol. 34, 2021. [Источник](https://proceedings.neurips.cc/paper/2021/hash/012d9fe15b2493f21902cd55603382ec-Abstract.html).

Ключ: `trauble2021prediction`. Per-point budgeted prediction updates, unlike whole-model admission.

[6] D. Cai, E. Mansimov, Y.-A. Lai, Y. Su, L. Shu, and Y. Zhang, “Measuring and Reducing Model Update Regression in Structured Prediction for NLP,” *Advances in Neural Information Processing Systems 35*, pp. 19384–19397, 2022. doi: [10.52202/068431-1409](https://doi.org/10.52202/068431-1409). [Источник](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7af8e3dfefe6e3141144197b8fa44f79-Abstract-Conference.html).

Ключ: `cai2022regression`. Structured NLP prediction; backward-congruent reranking.

[7] R. Schumann, E. Mansimov, Y.-A. Lai, N. Pappas, X. Gao, and Y. Zhang, “Backward Compatibility During Data Updates by Weight Interpolation,” *Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 2846–2861, 2024. doi: [10.18653/v1/2024.eacl-long.174](https://doi.org/10.18653/v1/2024.eacl-long.174). [Источник](https://aclanthology.org/2024.eacl-long.174/).

Ключ: `schumann2024bcwi`. Use final EACL 2024 publication, not a duplicate 2023 preprint entry.

[8] Y. Zhao, et al., “ELODI: Ensemble Logit Difference Inhibition for Positive-Congruent Training,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 46, no. 12, pp. 7529–7541, 2024. doi: [10.1109/TPAMI.2024.3392724](https://doi.org/10.1109/TPAMI.2024.3392724). [Источник](https://arxiv.org/abs/2205.06265).

Ключ: `zhao2024elodi`. Published TPAMI paper, not CVPR; ensemble distillation modifies training.

[9] S. Ricci, N. Biondi, F. Pernici, and A. Del Bimbo, “Mitigating Negative Flips via Margin Preserving Training,” *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 40, no. 11, pp. 8721–8730, 2026. doi: [10.1609/aaai.v40i11.37825](https://doi.org/10.1609/aaai.v40i11.37825). [Источник](https://arxiv.org/abs/2511.08322).

Ключ: `ricci2026margin`. Margin preservation in class-expansion updates; final AAAI metadata to verify via DOI registry.

[10] D. Baylor, et al., “TFX: A TensorFlow-Based Production-Scale Machine Learning Platform,” *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 1387–1395, 2017. doi: [10.1145/3097983.3098021](https://doi.org/10.1145/3097983.3098021). [Источник](https://research.google/pubs/tfx-a-tensorflow-based-production-scale-machine-learning-platform/).

Ключ: `baylor2017tfx`. Production model validation is established practice.

[11] TensorFlow Authors, “Tensorflow Model Analysis Model Validations,” 2021. [Источник](https://www.tensorflow.org/tfx/model_analysis/model_validations). **Техническая документация.**

Ключ: `tfma2021validation`. GenericValueThreshold and GenericChangeThreshold already support absolute and baseline-relative metric gates. Accessed 2026-12-17; not a peer-reviewed article.

[12] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, “A survey on concept drift adaptation,” *ACM Computing Surveys*, vol. 46, no. 4, pp. 44:1–44:37, 2014. doi: [10.1145/2523813](https://doi.org/10.1145/2523813). [Источник](https://mpechen.win.tue.nl/publications/pubs/Gama_ACMCS_AdaptationCD_accepted.pdf).

Ключ: `gama2014drift`. Distinguish controlled visual distribution shifts from changing label semantics.

[13] A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola, “A Kernel Two-Sample Test,” *Journal of Machine Learning Research*, vol. 13, pp. 723–773, 2012. [Источник](https://jmlr.org/papers/v13/gretton12a.html).

Ключ: `gretton2012mmd`. MMD definition; does not certify our deployment rule.

[14] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, “Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition,” *Neural Networks*, vol. 32, pp. 323–332, 2012. doi: [10.1016/j.neunet.2012.02.016](https://doi.org/10.1016/j.neunet.2012.02.016). [Источник](https://www.ini.rub.de/upload/file/1470692859_c57fac98ca9d02ac701c/stallkampetal_gtsrb_nn_si2012.pdf).

Ключ: `stallkamp2012gtsrb`. Dataset journal reference; GTSRB is not an autonomous-driving safety validation.

[15] H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jegou, “Training data-efficient image transformers & distillation through attention,” *Proceedings of the 38th International Conference on Machine Learning*, vol. 139, pp. 10347–10357, 2021. [Источник](https://proceedings.mlr.press/v139/touvron21a.html).

Ключ: `touvron2021deit`. Использовать для описания фактически применённой архитектуры или метода.

[16] S. Mehta, and M. Rastegari, “MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer,” *International Conference on Learning Representations*, 2022. [Источник](https://openreview.net/forum?id=vh-0sUt8HlG).

Ключ: `mehta2022mobilevit`. Использовать для описания фактически применённой архитектуры или метода.

[17] Y. Li, et al., “EfficientFormer: Vision Transformers at MobileNet Speed,” *Advances in Neural Information Processing Systems 35*, pp. 12934–12949, 2022. doi: [10.52202/068431-0940](https://doi.org/10.52202/068431-0940). [Источник](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5452ad8ee6ea6e7dc41db1cbd31ba0b8-Abstract-Conference.html).

Ключ: `li2022efficientformer`. Использовать для описания фактически применённой архитектуры или метода.

[18] N. Setyawan, C.-C. Sun, M.-H. Hsu, W.-K. Kuo, and J.-W. Hsieh, “MicroViTv2: Beyond the FLOPs for Edge Energy-Friendly Vision Transformers,” *2026 IEEE International Conference on Image Processing (ICIP)*, pp. 1–6, 2026. doi: [10.1109/ICIP61757.2026.11629892](https://doi.org/10.1109/ICIP61757.2026.11629892). [Источник](https://arxiv.org/abs/2605.10148).

Ключ: `setyawan2026microvitv2`. Actual evaluated architecture is MicroViTv2-S2, not MicroViTv1, MobileViTv2 or SHViT; implementation pinned to b394e42765701115347e9ff55e4831d2a450e222.

[19] X. Bouthillier, et al., “Accounting for Variance in Machine Learning Benchmarks,” *Proceedings of Machine Learning and Systems*, vol. 3, 2021. [Источник](https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html).

Ключ: `bouthillier2021variance`. Use final proceedings authors, which differ from the earlier arXiv list.

[20] C. Dwork, V. Feldman, M. Hardt, T. Pitassi, O. Reingold, and A. Roth, “The reusable holdout: Preserving validity in adaptive data analysis,” *Science*, vol. 349, no. 6248, pp. 636–638, 2015. doi: [10.1126/science.aaa9375](https://doi.org/10.1126/science.aaa9375). [Источник](https://pubmed.ncbi.nlm.nih.gov/26250683/).

Ключ: `dwork2015holdout`. Adaptive reuse motivates a limitation; its protection mechanism is not implemented in our project.

## Дополнительные источники

Включать по смыслу и объёму статьи; три записи 2026 года ниже явно помечены как препринты.

[21] J. Feng, A. Gossmann, B. Sahiner, and R. Pirracchio, “Bayesian logistic regression for online recalibration and revision of risk prediction models with performance guarantees,” *Journal of the American Medical Informatics Association*, vol. 29, no. 5, pp. 841–852, 2022. doi: [10.1093/jamia/ocab280](https://doi.org/10.1093/jamia/ocab280). [Источник](https://pmc.ncbi.nlm.nih.gov/articles/PMC9006691/).

Ключ: `feng2022revision`. Online logistic revision with regret bounds relative to a locked model; not reproduced by our fixed-bank metric inequality.

[22] S. Lonkar, “Evidence-Governed Adoption of Self-Generated Updates in Autonomous AI Agents,” 2026. [Источник](https://arxiv.org/abs/2611.16378). **Препринт; рецензируемая публикация не подтверждена.**

Ключ: `lonkar2026adoption`. Fresh paired audits and reference-relative constraints; preprint, abstract-level comparison.

[23] J. M. Echterhoff, et al., “MUSCLE: A Model Update Strategy for Compatible LLM Evolution,” *Findings of the Association for Computational Linguistics: EMNLP 2024*, pp. 7320–7332, 2024. doi: [10.18653/v1/2024.findings-emnlp.430](https://doi.org/10.18653/v1/2024.findings-emnlp.430). [Источник](https://aclanthology.org/2024.findings-emnlp.430/).

Ключ: `echterhoff2024muscle`. Compatibility adapters for LLM updates, not a computer-vision admission baseline.

[24] X. Zuo, Y. Xiao, X. Cao, W. Wang, and J. S. Dong, “DT4LM: Differential Testing for Reliable Language Model Updates in Classification Tasks,” *IEEE Transactions on Software Engineering*, vol. 51, no. 12, pp. 3558–3573, 2025. doi: [10.1109/TSE.2025.3622251](https://doi.org/10.1109/TSE.2025.3622251). [Источник](https://doi.org/10.1109/TSE.2025.3622251).

Ключ: `zuo2025dt4lm`. Differential regression-input generation; abstract-level comparison only; not reproduced.

[25] J. Sheng, and Y. Lu, “No Universal Signal Predicts Sample-Level LLM Regression under Version Updates,” 2026. [Источник](https://arxiv.org/abs/2608.13607). **Препринт; рецензируемая публикация не подтверждена.**

Ключ: `sheng2026signals`. Preprint; inference-time regression signals, not whole-model release gates. Abstract-level comparison.

[26] M. Usama, and M. S. Qadir, “Where Did the Update Go? Certifying Declared Change Envelopes for Model Updates,” 2026. [Источник](https://arxiv.org/abs/2611.04192). **Препринт; рецензируемая публикация не подтверждена.**

Ключ: `usama2026envelopes`. Preprint; statistical leakage certificates and composition. Our fixed-bank inequality is not such a certificate. Abstract-level comparison.

## Проверка оформления и статуса

- BCWI цитируется по EACL 2024, а ELODI — по окончательной статье TPAMI 2024. Препринт и окончательная публикация одной работы не считаются двумя независимыми источниками.
- Для Feng et al. используется год тома Biometrics 2021; ранняя онлайн-публикация датирована 2020.
- У Positive-Congruent Training есть расхождение пагинации: DOI/IEEE указывает 14294–14303, открытый CVF PDF начинается с 14299. Здесь выбрана пагинация DOI/IEEE.
- Для MicroViTv2-S2 найден именно ICIP 2026 DOI; MicroViT v1 и SHViT не подменяют реально использованную модель.
- В основной подборке 19 научных публикаций и 1 техническая документация; в резерве 3 научные публикации и 3 препринта.
- Наличие DOI, Crossref-записи или PubMed не доказывает включение конкретной работы в Scopus/WoS. Официальный доступ к этим индексам здесь не использован; требуемую конференцией долю необходимо подтвердить по окончательному списку перед подачей. Все DOI и названия готовы для такого поиска. Самоцитирование зависит от окончательного состава авторов и списка ссылок.
