# **<ins>Injury Prediction Using Machine Learning</ins>**

An academic machine learning and web-based analytics project focused on exploring workload, performance metrics, and injury records to support injury risk analysis, data visualization, and predictive modeling.

## **<ins>Overview</ins>**

This project combines dataset preprocessing, exploratory data analysis, machine learning workflows, and a web interface to inspect workload and injury data:

* **Workload & Injury Analysis:** Examines game workload (`game_workload.csv`), player/subject metrics (`metrics.csv`), historical injury records (`injuries.csv`), and integrated datasets (`mergedData.csv`).
* **ML & Data Pipeline:** Organizes preprocessing, modeling/execution, and visualization across dedicated Python modules (`datapreprocessing.py`, `main.py`, `spin.py`, `spinmlviz.py`).
* **Interactive Web Views:** Uses HTML templates (`templates/`) paired with static assets (`static/`) for dashboards, dataset exploration, statistical summaries, preprocessing steps, and ML results (**classification**, **clustering**, and **comparative analysis**).

---

## **<ins>Project Structure</ins>**

```text
Injury-prediction-using-machine-learning/
├── datasets/
│   ├── game_workload.csv
│   ├── injuries.csv
│   ├── mergedData.csv
│   └── metrics.csv
├── static/
│   ├── bower_components/
│   ├── dist/
│   ├── graphs/
│   └── images/
├── templates/
│   ├── algorithms.html
│   ├── classification.html
│   ├── clustering.html
│   ├── compana.html
│   ├── cp.html
│   ├── cpstat.html
│   ├── datasetdetails.html
│   ├── datasetview.html
│   ├── dataviz.html
│   ├── distribution.html
│   ├── finaldata.html
│   ├── frequency.html
│   ├── home.html
│   ├── index.html
│   ├── injuries.html
│   ├── injuriesD.html
│   ├── merged.html
│   ├── mergedD.html
│   ├── metrics.html
│   ├── metricsD.html
│   ├── pp1.html
│   ├── pp2.html
│   ├── pp3.html
│   ├── pp4.html
│   ├── preprocessing.html
│   ├── sidebar.html
│   ├── statdetails.html
│   ├── terminology.html
│   ├── visualizations.html
│   ├── workoverload.html
│   └── workoverloadD.html
├── datapreprocessing.py
├── main.py
├── spin.py
└── spinmlviz.py
Key Components
1. Datasets (datasets/)
game_workload.csv – Workload and activity data across games/sessions.

injuries.csv – Injury occurrences and related attributes.

metrics.csv – Performance, physiological, or tracking metrics.

mergedData.csv – Combined/integrated dataset used for downstream analysis and modeling.

2. Core Python Scripts
datapreprocessing.py – Handles data cleaning, transformation, merging, and preparation of input datasets.

main.py – Main application/entry point coordinating routes, workflows, or execution.

spin.py – Handles machine learning model training, evaluation, or predictive logic.

spinmlviz.py – Generates or manages visualizations and ML result views.

3. Frontend & Views (templates/ & static/)
Core & Navigation: index.html, home.html, sidebar.html, terminology.html

Dataset & Detail Views: datasetview.html, datasetdetails.html, finaldata.html, injuries.html, injuriesD.html, merged.html, mergedD.html, metrics.html, metricsD.html, workoverload.html, workoverloadD.html

Preprocessing & Statistics: preprocessing.html, pp1.html–pp4.html, statdetails.html, distribution.html, frequency.html, cp.html, cpstat.html

ML & Visualization: algorithms.html, classification.html, clustering.html, compana.html, dataviz.html, visualizations.html

Static Assets (static/) – Contains frontend libraries (bower_components/, dist/) along with saved charts and images (graphs/, images/).

Getting Started
Prerequisites
Python 3.x

Required Python packages (for example: numpy, pandas, scikit-learn, matplotlib/seaborn, and a web framework such as Flask)

Installation & Running
Clone the repository:

Bash
git clone [https://github.com/pratikfutane/Injury-prediction-using-machine-learning.git](https://github.com/pratikfutane/Injury-prediction-using-machine-learning.git)
cd Injury-prediction-using-machine-learning
Install dependencies:

Bash
pip install -r requirements.txt
(If a requirements.txt file is not present, install the packages imported in datapreprocessing.py, main.py, spin.py, and spinmlviz.py.)

Run the application:

Bash
python main.py
Academic Context
Developed as an academic project applying data preprocessing, statistical exploration, visualization, and machine learning techniques to workload and injury datasets.
