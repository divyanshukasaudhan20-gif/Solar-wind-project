# Solar Wind Anomaly Detection and Physical Event Classification

## 1. Project Overview

This project focuses on identifying anomalous solar wind conditions
using statistical and unsupervised machine learning techniques, followed
by the physical classification of detected events.

The objective is to identify unusual variations in solar wind
parameters, investigate their possible physical origins, and examine
their relationship with geomagnetic disturbances.

The project combines two anomaly detection approaches:

1.  **Statistical Anomaly Detection** -- identifies unusual deviations
    in solar wind parameters using rolling statistical thresholds.
2.  **Isolation Forest** -- identifies unusual multivariate patterns
    using an unsupervised machine learning algorithm.

The outputs of both detectors are combined to construct anomalous
intervals. These intervals are subsequently classified into possible
physical categories, including ICMEs, SIR/CIRs, high-speed streams and
interplanetary shocks.

------------------------------------------------------------------------

## 2. Project Objectives

-   Detect anomalous solar wind observations.
-   Compare statistical anomaly detection with Isolation Forest.
-   Identify intervals of unusual solar wind activity.
-   Classify detected intervals according to their possible physical
    origin.
-   Investigate the geoeffectiveness of detected events using the Dst
    index.
-   Evaluate anomaly detection against the available Richardson--Cane
    ICME catalogue.

------------------------------------------------------------------------

## 3. Dataset and Parameters

The project uses hourly solar wind and geomagnetic observations from the
OMNI dataset.

The processed dataset contains **96,087 hourly observations**, covering
2014 to January 2025.

### Parameters used

  Parameter   Description
  ----------- ------------------------------------------------------
  Vsw         Solar wind speed (km/s)
  Np          Proton number density (cm⁻³)
  Tp          Proton temperature (K)
  B_mag       Interplanetary magnetic field magnitude (nT)
  Bz_gsm      North-south component of IMF in GSM coordinates (nT)
  Dst         Geomagnetic disturbance index (nT)

Additional derived features include:

-   `dV_dt`: Change in solar wind speed.
-   `dB_dt`: Change in magnetic field magnitude.
-   `dNp_dt`: Change in proton density.
-   `P_dyn`: Solar wind dynamic pressure.

These derived features help capture rapid changes and interactions that
may not be evident from the primary parameters alone.

### EDA observations

The exploratory data analysis showed substantial variability in solar
wind parameters.

  Parameter          Mean   Median
  ----------- ----------- --------
  Vsw              418.23    398.0
  Np                 6.48      5.1
  Tp            87,987.09   63,483
  B_mag              5.69      5.0
  Bz_gsm           -0.084     -0.1
  Dst              -10.98     -8.0

Extreme values and skewed distributions support the use of robust
statistical techniques and tree-based anomaly detection.

------------------------------------------------------------------------

## 4. Statistical Anomaly Detection

The statistical detector identifies observations that deviate
significantly from their local background behaviour.

A rolling robust statistical approach is used, based on the median and
Median Absolute Deviation (MAD).

The rolling window is designed to capture changing solar wind background
conditions rather than comparing every observation against a single
global mean and standard deviation.

The robust deviation is calculated using:

\[ Z\_{`\mathrm{robust}`{=tex}} = `\frac{x-\mathrm{Median}(x)}`{=tex}
{1.4826 `\times `{=tex}MAD} \]

A threshold of approximately 3.5 is used to identify significant
deviations.

The detector considers the physical direction of variation where
appropriate:

-   Increased solar wind speed.
-   Increased proton density.
-   Increased proton temperature.
-   Increased magnetic field magnitude.
-   Strongly negative Bz GSM values.

The output is stored in the `stat_anomaly` column.

------------------------------------------------------------------------

## 5. Unsupervised Machine Learning: Isolation Forest

### Why Isolation Forest?

Isolation Forest was selected because the project does not have a
sufficiently comprehensive and reliable set of labelled hourly
observations covering all relevant solar wind event categories.

The algorithm identifies unusual observations by isolating data points
through random feature selection and partitioning.

Anomalous observations generally require fewer partitions to become
isolated.

Unlike supervised classification, Isolation Forest does not require
predefined anomaly labels during training.

### Feature selection

The model uses nine features:

1.  Vsw
2.  Np
3.  Tp
4.  B_mag
5.  Bz_gsm
6.  dV_dt
7.  dB_dt
8.  dNp_dt
9.  P_dyn

### Preprocessing

`RobustScaler` is used to scale the input features.

This is suitable for solar wind observations because the distributions
contain extreme values and outliers.

### Model configuration

  Parameter              Value
  ---------------------- ------------------
  Algorithm              Isolation Forest
  Number of estimators   200
  Contamination          0.04
  Random state           42
  Parallel processing    -1
  Scaling                RobustScaler

### Justification for 4% contamination

The contamination parameter determines the expected proportion of
observations that the model flags as anomalies. It is an operational
threshold, not a measurement of the true physical anomaly frequency.

A contamination value of 4% was retained as a practical baseline.

A sensitivity analysis showed that increasing contamination increases
the number of detected ICME events, but also increases the total number
of flagged observations substantially.

For example:

-   At 4% contamination, 3,844 observations are flagged.
-   At 8% contamination, approximately 7,687 observations are flagged.

The increase in anomaly volume does not produce a comparable improvement
in anomaly-hour concentration within catalogue ICMEs.

Therefore, 4% was retained to balance detection coverage and the number
of flagged observations. It should not be interpreted as a
scientifically established optimal value.

### Anomaly score

The model uses `score_samples()` to calculate anomaly scores. The sign
is reversed so that higher values represent more anomalous observations.

The resulting outputs are stored in:

-   `ml_anomaly`
-   `ml_anomaly_score`

------------------------------------------------------------------------

## 6. Why Supervised Learning Was Not Selected

Supervised learning was considered but not selected as the primary
anomaly detection approach.

The main limitation was the absence of a comprehensive, reliable and
time-aligned labelled dataset covering every hourly observation and all
relevant solar wind event categories.

The available ICME catalogue provides event-level information for
selected ICME events. However, it does not provide complete labels for
every anomalous observation or every physical phenomenon, such as
SIR/CIRs, HSSs and shocks.

Using the catalogue directly as supervised training labels would
introduce several problems:

1.  **Incomplete labels:** Not every physical event in the solar wind is
    represented in the available catalogue.
2.  **Unlabelled anomalies:** Some genuinely unusual observations may
    not have corresponding catalogue entries.
3.  **False-negative labelling:** Treating every observation without a
    catalogue match as normal would incorrectly label some unlisted
    events as negative examples.
4.  **Label imbalance:** The number of labelled event observations would
    be small compared with the total number of hourly observations.
5.  **Incomplete representation of physical phenomena:** Training on
    ICME catalogue labels alone would not adequately represent all the
    physical event categories the project aims to identify.

NASA OMNI provides solar wind and geomagnetic measurements; it does not
independently provide complete ground-truth anomaly labels for this
classification task.

Consequently, training a supervised model using incomplete catalogue
labels could result in biased learning and misleading evaluation.

Isolation Forest was therefore selected as an unsupervised approach that
can identify unusual multivariate patterns without requiring complete
labels.

**This does not imply that supervised learning is inherently inferior.**
A supervised approach could be explored in future work if a
comprehensive, accurately time-aligned and independently validated
labelled dataset becomes available.

------------------------------------------------------------------------

## 7. Combining Statistical and ML Detection

The final anomaly flag is obtained using the logical OR of the two
detection methods:

\[ A\_{`\mathrm{combined}`{=tex}} = A\_{`\mathrm{statistical}`{=tex}}
`\lor `{=tex}A\_{`\mathrm{ML}`{=tex}} \]

An observation is considered anomalous if either detector identifies it.

This approach combines the sensitivity of statistical deviations with
the multivariate anomaly detection capability of Isolation Forest.

### Detection comparison

  Metric                             Result
  -------------------------------- --------
  Total observations                 96,087
  Statistical anomalies              11,978
  Statistical anomaly percentage     12.47%
  Isolation Forest anomalies          3,844
  ML anomaly percentage               4.00%
  Observations detected by both       3,373
  Jaccard similarity                  0.271

The Jaccard similarity is calculated as:

\[ J(A,B)=`\frac{|A\cap B|}{|A\cup B|}`{=tex} \]

The value of 0.271 indicates partial overlap between the two detectors.
They identify some common unusual observations but also capture
different patterns.

------------------------------------------------------------------------

## 8. Construction of Anomalous Intervals

Individual anomalous timestamps are grouped into continuous event
intervals.

The interval construction uses the combined anomaly flag.

Observations separated by a gap of at most three hours are merged into
the same interval.

Intervals with a duration shorter than two hours are excluded from the
final catalogue.

For every interval, the following information is calculated:

-   Start and end timestamps.
-   Duration.
-   Number of statistically flagged hours.
-   Number of ML-flagged hours.
-   Maximum solar wind speed.
-   Maximum proton density.
-   Maximum proton temperature.
-   Maximum magnetic field magnitude.
-   Minimum Bz GSM.
-   Minimum Dst within the interval and the following 24 hours.

**Note:** Since intervals separated by gaps of up to three hours are
merged, the reported duration can include intervening hours that were
not themselves flagged as anomalous. The separate `stat_hours` and
`ml_hours` columns count flagged observations.

------------------------------------------------------------------------

## 9. Physical Event Classification

Detected intervals are assigned possible physical classifications using
catalogue matching and rule-based physical criteria.

The classification priority is:

### 9.1 Catalog-confirmed ICME

An interval is classified as a catalog-confirmed ICME if it overlaps
with an event in the Richardson--Cane ICME catalogue, allowing a 12-hour
tolerance around the interval boundaries.

### 9.2 Interplanetary Shock

An interval is classified as an interplanetary shock when:

-   Maximum solar wind speed change (`dV_dt`) exceeds 60.
-   Maximum magnetic field change (`dB_dt`) exceeds 4.

### 9.3 Unlisted ICME / Magnetic Cloud

An interval is classified as an unlisted ICME or magnetic cloud
candidate when:

-   Maximum magnetic field magnitude exceeds 12 nT.
-   Mean proton temperature is below 60% of the expected temperature
    calculated from the solar wind speed.

### 9.4 Stream Interaction Region (SIR/CIR)

An interval is classified as a SIR/CIR candidate when:

-   Maximum proton density exceeds 15 cm⁻³.
-   Maximum magnetic field magnitude exceeds 10 nT.
-   Maximum solar wind speed change exceeds 20.

### 9.5 High-Speed Stream (HSS)

An interval is classified as an HSS candidate when:

-   Maximum solar wind speed exceeds 550 km/s.
-   Maximum proton density remains below 8 cm⁻³.

### 9.6 Unclassified Solar Wind Transient

Intervals that do not satisfy any of the above criteria are classified
as unclassified solar wind transients.

**Important:** These classifications are heuristic, rule-based
assignments. Apart from catalogue-matched ICMEs, they should be treated
as candidate physical interpretations rather than independently
confirmed event labels. The order of the rules also determines the final
assigned category when multiple signatures overlap.

------------------------------------------------------------------------

## 10. Geoeffectiveness Analysis

The Dst index is used to investigate the geomagnetic response associated
with detected solar wind intervals.

The minimum Dst value is calculated over the interval and the subsequent
24 hours.

An interval is considered geoeffective when:

\[ Dst `\leq -50`{=tex} `\mathrm{nT}`{=tex} \]

Storm categories are assigned as follows:

  Minimum Dst             Category
  ----------------------- ------------------
  Dst ≤ -200 nT           Severe Storm
  -200 \< Dst ≤ -100 nT   Intense Storm
  -100 \< Dst ≤ -50 nT    Moderate Storm
  -50 \< Dst ≤ -30 nT     Weak Storm
  Dst \> -30 nT           Non-Geoeffective

A scatter plot of minimum Bz GSM against minimum Dst is generated to
examine the relationship between southward IMF conditions and
geomagnetic disturbances.

------------------------------------------------------------------------

## 11. Final Results

### Overall detection results

  Metric                                  Result
  ---------------------------- -----------------
  Total hourly observations               96,087
  Statistical anomalies          11,978 (12.47%)
  Isolation Forest anomalies       3,844 (4.00%)
  Overlap between detectors          3,373 hours
  Jaccard similarity                       0.271
  Total anomalous intervals                1,126
  Geoeffective intervals                     253

### Physical classification results

  Physical classification                 Number of intervals
  ------------------------------------- ---------------------
  Unclassified Solar Wind Transient                       575
  ICME (Catalog Confirmed)                                198
  Stream Interaction Region (SIR/CIR)                     161
  High-Speed Stream (HSS)                                 143
  Interplanetary Shock                                     47
  ICME / Magnetic Cloud (Unlisted)                          2
  **Total**                                         **1,126**

### Richardson--Cane ICME catalogue evaluation

Only catalogue events overlapping the available dataset period are
included in this evaluation.

  Metric                                         Result
  ----------------------------------------- -----------
  Catalogue ICMEs within dataset coverage           174
  ICMEs overlapping combined anomalies              155
  ICME event coverage                         **89.1%**

The coverage is calculated as:

\[ `\text{ICME Event Coverage}`{=tex} =
`\frac{\text{Catalogue ICMEs overlapping anomalies}}`{=tex}
{`\text{Catalogue ICMEs within dataset coverage}`{=tex}}
`\times 100`{=tex} \]

This evaluation uses the combined statistical and Isolation Forest
anomaly flag.

Therefore, 89.1% represents catalogue event coverage by the combined
detector. It is not the standalone recall of Isolation Forest and should
not be interpreted as overall model accuracy.

------------------------------------------------------------------------

## 12. Limitations

1.  **Incomplete event labels:** The available catalogues do not provide
    complete ground-truth labels for every hourly observation and
    physical event category.
2.  **Unsupervised detection:** Isolation Forest identifies statistical
    patterns of unusual behaviour; an anomaly is not automatically a
    physically confirmed solar wind event.
3.  **Contamination parameter:** The 4% contamination setting is a
    practical operating choice, not a measured physical anomaly
    frequency.
4.  **Heuristic classification:** SIR/CIR, HSS, shock and unlisted ICME
    classifications are based on threshold rules and require independent
    physical validation.
5.  **HSS detection:** Isolation Forest does not identify every interval
    classified as HSS. The ML flag is present in only 50 of the 143
    HSS-classified intervals in the final combined catalogue. This is a
    descriptive result, not an independently measured HSS recall.
6.  **Interval merging:** Merging observations separated by up to three
    hours can combine nearby but physically distinct activity.
7.  **Retrospective analysis:** The Isolation Forest model is fitted on
    the available dataset as a whole. The results are therefore
    retrospective and do not establish real-time forecasting
    performance.
8.  **ICME evaluation:** The reported 89.1% event coverage is based on
    overlap with the available Richardson--Cane catalogue and the
    combined detector. It does not establish detection accuracy for all
    physical event types.

------------------------------------------------------------------------

## 13. Future Improvements

-   Incorporate independently validated catalogues for SIR/CIRs and HSS
    events.
-   Improve physical classification using event-specific temporal and
    physical characteristics.
-   Investigate alternative unsupervised algorithms and anomaly scoring
    techniques.
-   Develop an independently labelled evaluation dataset.
-   Evaluate the model on a temporally held-out dataset.
-   Explore real-time anomaly detection and early-warning capabilities.

------------------------------------------------------------------------

## 14. Project Structure

``` text
SolarWindProject/
│
├── clean_data.py
├── detect_anomalies.py
├── physics_and_dst.py
├── app.py
├── requirements.txt
│
└── results/
    ├── clean_solar_wind_2014_2024.csv
    ├── anomaly_predictions.csv
    ├── final_anomalous_intervals.csv
    ├── icme_catalog_2014_2024.csv
    └── chart3_geoeffectiveness.png
```

Additional EDA charts and intermediate outputs may also be present in
the results directory.

------------------------------------------------------------------------

## 15. How to Run

### Step 1: Install dependencies

``` bash
pip install -r requirements.txt
```

### Step 2: Prepare the data

``` bash
python clean_data.py
```

### Step 3: Run anomaly detection

``` bash
python detect_anomalies.py
```

### Step 4: Generate physical classifications and geoeffectiveness results

``` bash
python physics_and_dst.py
```

The final anomalous interval catalogue and geoeffectiveness
visualization are saved in the `results/` directory.

------------------------------------------------------------------------

## 16. Conclusion

This project implements a combined statistical and unsupervised machine
learning framework for detecting anomalous solar wind conditions.

Statistical anomaly detection and Isolation Forest identify
complementary patterns in the observations. Their combined output is
used to construct anomalous intervals, which are then investigated
through catalogue matching, physical threshold-based classification and
Dst-based geoeffectiveness analysis.

The combined detector identifies 1,126 anomalous intervals, of which 253
are associated with Dst values at or below -50 nT. It also overlaps with
155 out of 174 Richardson--Cane catalogue ICMEs within the available
dataset period, corresponding to an event coverage of 89.1%.

The results demonstrate the usefulness of combining statistical and
unsupervised approaches for exploratory solar wind anomaly detection,
while highlighting the need for more comprehensive event catalogues and
independent validation of physical classifications.
