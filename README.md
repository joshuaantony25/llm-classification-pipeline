# LLM Transaction Classification Pipeline

Reduced manual data labeling by ~60% by building a GPT-4 powered 
classification pipeline for blockchain transaction events.

## Problem
Raw blockchain event descriptions from Kafka pipelines required 
manual categorization before downstream analytics teams could use them.
Thousands of events daily made manual labeling unsustainable.

## Solution
Built an automated classification pipeline using GPT-4 with few-shot 
prompting, rule-based fallback, Airflow orchestration, and MLflow 
experiment tracking.