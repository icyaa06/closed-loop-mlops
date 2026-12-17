# Проверка новизны и ближайших работ

Проверено 17 декабря 2026 года. Проведён целевой поиск и просмотр ссылок ближайших работ; это не systematic review и не доказательство мирового первенства. Подробности поиска: `literature_search_log.json`; 26 библиографических записей: `BIBLIOGRAPHY_IEEE.md` и `references.bib`; сравнение 17 ближайших источников: `novelty_comparison.csv`.

## Вывод, определяющий позиционирование

Выбор начальной либо последней принятой модели как опоры уже представлен в [Feng, Emerson and Simon, Biometrics 2021, §3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7946712/): aACP-Baseline и aACP-Reset. У них используются статистические проверки на новых мониторинговых данных; в нашем эксперименте — эмпирические пороги фиксированного банка и общий bank-gain фильтр.

Поэтому нельзя заявлять новизной сам initial-reference принцип, идею накопления допуска при последовательных обновлениях или защиту через метрики относительно опоры. Технические пороги также представлены в [TFMA Model Validations](https://www.tensorflow.org/tfx/model_analysis/model_validations). Связь общей accuracy с отдельными новыми ошибками исследовалась ранее, в том числе [Yan et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf).

## Что остаётся вкладом нашего исследования

Рабочее название: **When Do Model Admission References Matter? A Diagnostic Study of Closed-Loop Vision Updates**.

1. Воспроизводимое сравнение четырёх политик на четырёх конкретных компактных архитектурах в заданных controlled-shift сценариях: 96 основных development-траекторий; отдельная историческая когорта; независимая начальная/финальная проверка готовых моделей.
2. Диагностика того, почему два правила допуска практически не различились: в 989 попытках с одинаковыми parent и candidate общий gain прошёл только 13 раз; clean-проверки различились 16 раз, но 15 различий были скрыты общим запретом. Это диагностические счётчики наблюдавшегося эксперимента, не новые статистические оценки мощности.
3. Разбор того, что агрегатная стабильность скрывает: новые и исправленные ошибки, чувствительность единственного отличия к seed и ухудшение отдельных классов. Этот анализ уточняет границы применимости, не доказывает лучший метод.

Такая комбинация составляет конкретный эмпирический материал. В проверенной подборке не выявлен идентичный эксперимент с нашим точным дизайном, но уникальность сочетания настроек сама по себе не доказывает научную новизну. Ценность статьи должна следовать из диагностических выводов и воспроизводимости; принятие публикации не гарантируется.

## Близкие направления

Подробное сопоставление находится в CSV. [BCWI, EACL 2024](https://aclanthology.org/2024.eacl-long.174/) меняет веса кандидата; [ELODI, TPAMI 2024](https://arxiv.org/abs/2205.06265) меняет обучение посредством дистилляции ансамбля; [MPT, AAAI 2026](https://arxiv.org/abs/2511.08322) работает с сохранением margin при добавлении классов. Мы не запускали эти методы в одинаковых условиях и не сравниваем их опубликованные числа с нашими как общий benchmark.

[Träuble et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/012d9fe15b2493f21902cd55603382ec-Abstract.html) рассматривает обновление предсказаний по отдельным примерам; наше решение относится к целой модели. [Srivastava et al., KDD 2020](https://www.microsoft.com/en-us/research/publication/an-empirical-analysis-of-backward-compatibility-in-machine-learning-systems/) показывает, что эмпирическая диагностика совместимости обновлений уже имеет предшественников. Поэтому формулировка «первая эмпирическая работа о regression» также исключена.

В дополнительные источники включены [MUSCLE](https://aclanthology.org/2024.findings-emnlp.430/), [DT4LM](https://doi.org/10.1109/TSE.2025.3622251) и три явно помеченных препринта 2026 года. Они расширяют контекст, но не являются измеренными базовыми методами нашего эксперимента. Наименование «новая теорема» не подходит к элементарной границе фиксированного банка; она не заменяет гарантии онлайн-процедур, например [Feng et al., JAMIA 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9006691/).

## Формулировки для статьи

Допустимо: «We revisit initial- and incumbent-referenced empirical admission rules and diagnose when a shared adaptation-gain requirement prevents their differences from affecting deployment.»

Допустимо: «The experiment identifies a restrictive decision bottleneck and illustrates the difference between aggregate retention and class-wise regression.»

Исключить: «We introduce the first initial-reference gate»; «our method outperforms existing backward-compatible learning methods»; «equivalence is established»; «generalization to unseen corruption types is demonstrated»; «population safety is guaranteed».

## Изменения после проверки

Подготовлены короткие дополнительные анализы без обучения: `results/analysis/robustness_audit/`. Исходные прогнозы, модели, пороги и протокол не изменены. Первые отчёты сохранены как исторические результаты; данная проверка новизны уточняет их предварительное позиционирование. Незавершённая held-out часть, n=3 и неизвестные test-track IDs остаются ограничениями.
