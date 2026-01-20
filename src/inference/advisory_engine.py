def advisory(predictions, crops):
    advice = []
    for pred, crop in zip(predictions, crops):
        if pred == 'High':
            advice.append(f"Alert: High disease risk for {crop}. Take preventive measures.")
        elif pred == 'Medium':
            advice.append(f"Moderate risk for {crop}. Monitor crops closely.")
        else:
            advice.append(f"Low risk for {crop}. Continue regular farming practices.")
    return advice
