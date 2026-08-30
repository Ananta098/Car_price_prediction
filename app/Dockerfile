FROM python:3.11-slim

WORKDIR /app

# Install dependencies first 
COPY code/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app code and the trained model
COPY code/ .

EXPOSE 8050

# gunicorn serves the Flask server Dash wraps (app.server) 
CMD ["gunicorn", "--bind", "0.0.0.0:8050", "app:server"]
