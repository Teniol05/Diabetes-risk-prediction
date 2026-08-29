### Project Title: 
A SYSTEM FOR DIABETIC RISK ASSESSMENT USING GRADIENT 
BOOSTING AND LARGE LANGUAGE MODEL  
### Executive Summary: 
"This project developed a machine learning framework to predict Type 2 Diabetes using the CDC’s BRFSS dataset. To ensure clinical validity, the dataset was balanced (50/50 split) to prevent accuracy bias.


### Logistic Regression: 
Established a baseline with 76.2% Sensitivity.

### Random Forest: 
Improved performance but showed initial signs of overfitting.

### Gradient Boosting (Final Model): 
Achieved the highest performance with 79.5% Sensitivity (Recall) and 74.9% Accuracy. Crucially, this model demonstrated exceptional stability with a generalization gap of only 0.3% between training and testing data.

### Key Findings: 
Feature Importance analysis revealed that General Health Perception and High Blood Pressure were the strongest predictors of diabetes, aligning with the medical definition of Metabolic Syndrome. Surprisingly, demographic factors like Gender and Smoking Status showed negligible predictive power in this specific dataset.

### Conclusion: 
The final Gradient Boosting model serves as a highly effective, non-invasive screening tool. By prioritizing high sensitivity (Recall), the model minimizes false negatives, ensuring that potential diabetic patients are flagged for further medical testing."
