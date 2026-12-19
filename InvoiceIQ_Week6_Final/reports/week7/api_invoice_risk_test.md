# InvoiceIQ API - Invoice Risk Test

## Endpoint
POST /predict/invoice-risk

## Test Status
Successful (HTTP 200)

## Response
- Late Payment Probability: 0.9202 (92.02%)
- Expected Delay: 5.25 days
- Invoice Risk: HIGH

## Validation
- Accepted all 18 required input fields.
- Successfully loaded and executed the trained classifier.
- Successfully loaded and executed the trained regression model.
- Returned the expected JSON response.

## Note
The test used an existing invoice from the project dataset.
This validates API integration, not independent model performance.