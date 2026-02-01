# End-to-End System Walkthrough (Executive View)

## 1. The Strategy: "The Gladiator Arena"
You asked: *"Are we using all 3 approaches or just the best one?"*

**Answer: We test all 3, but we only "hire" the winner.**

Think of it like hiring a new employee. We interview three candidates for the job of "Classifying Tickets":
1.  **Candidate A (Logistic Regression)**: Good at simple, linear decisions. Fast but basic.
2.  **Candidate B (Random Forest)**: Excellent at complex patterns. A bit slower, but very smart.
3.  **Candidate C (SVM)**: rigorous and precise, but can be rigid.

**What happens in the code:**
Every time we retrain, the system forces these three to compete against each other.
*   *Result*: In our latest test, **Candidate B (Random Forest)** scored **75% accuracy**, beating the others.
*   *Outcome*: The system **discards** candidates A and C. Only the Random Forest is saved and deployed to the live dashboard.
*   *Why?* This safeguards performance. If your data changes and "Candidate A" becomes better next month, the system will automatically switch to it.

---

## 2. The Journey of a Ticket (End-to-End)

Here is exactly what happens when a customer submits a generic complaint like *"My internet is down and I can't work."*

### Step 1: The Input (Raw Data)
*   **What it is**: The messy text the user typed.
*   **Component Used**: `preprocess.py`
*   **Action**: The system cleans it up. It removes "garbage" (email signatures, weird symbols) and focuses on key words: "internet", "down", "work".

### Step 2: The Translator (Vectorization)
*   **What it is**: Converting words to numbers.
*   **Component Used**: `TF-IDF` (Term Frequency model).
*   **Action**: It turns "internet down" into a barcode of numbers: `[0.82, 0.15, 0.00, ...]`.
*   *Note*: The machine doesn't know what "internet" is; it just recognizes this specific barcode.

### Step 3: The Brain (The Classifiers)
*   **What it is**: The "Winner" from our Gladiator Arena (Random Forest).
*   **Action**: We actually use **three separate winners** for three different jobs:
    1.  **Priority Brain**: Looks at the barcode -> *Decides "Critical"* (because of "down" + "can't work").
    2.  **Department Brain**: Looks at the barcode -> *Decides "Technical Support"* (because of "internet").
    3.  **Type Brain**: Looks at the barcode -> *Decides "Incident"* (something is broken).

### Step 4: The Dashboard (Analytics)
*   **What it is**: The screen you look at (`app.py`).
*   **Action**: The dashboard aggregates these decisions.
    *   It sees the **Critical** tag -> Adds +1 to the Red Box.
    *   It sees **Technical Support** -> Adds a bar to the Department Chart.
    *   It sees the relationship -> "Technical Support has 1 new Critical Incident."

---

## 3. System Diagram

```mermaid
graph TD
    User[Customer Types Issue] --> Cleaner[Cleaning Station]
    Cleaner --> Translator[Translator (Numbers)]
    
    subgraph "The AI Brains (The Winners)"
        Translator --> P_Model[Priority Model]
        Translator --> D_Model[Department Model]
        Translator --> T_Model[Type Model]
    end
    
    P_Model --> Result1[High Priority]
    D_Model --> Result2[Tech Support]
    T_Model --> Result3[Incident]
    
    Result1 --> Dash[Executive Dashboard]
    Result2 --> Dash
    Result3 --> Dash
```
