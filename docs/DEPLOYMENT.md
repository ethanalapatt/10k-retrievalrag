# Deployment Guide

This guide covers various deployment options for the AI Research Copilot.

## 🚀 Quick Deployment Options

### 1. Local Development

```bash
# Clone repository
git clone https://github.com/yourusername/ai-research-copilot.git
cd ai-research-copilot

# Setup environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# Run
streamlit run app.py
```

### 2. Docker Deployment

```bash
# Build and run
docker build -t ai-research-copilot .
docker run -p 8501:8501 -e OPENAI_API_KEY=your_key ai-research-copilot

# Or use docker-compose
docker-compose up -d
```

### 3. Cloud Deployment

#### Streamlit Cloud
1. Push to GitHub repository
2. Connect to Streamlit Cloud
3. Add secrets in Streamlit Cloud dashboard
4. Deploy automatically

#### Heroku
```bash
# Install Heroku CLI and login
heroku create your-app-name
heroku config:set OPENAI_API_KEY=your_key
git push heroku main
```

## 🏗️ Production Deployment

### Docker with PostgreSQL

```yaml
# docker-compose.prod.yml
version: '3.8'
services:
  app:
    build: .
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=postgresql://user:pass@postgres:5432/rag_db
    depends_on:
      - postgres
  
  postgres:
    image: pgvector/pgvector:pg15
    environment:
      - POSTGRES_DB=rag_db
      - POSTGRES_USER=rag_user
      - POSTGRES_PASSWORD=secure_password
    volumes:
      - postgres_data:/var/lib/postgresql/data

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - app

volumes:
  postgres_data:
```

### Kubernetes Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-research-copilot
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ai-research-copilot
  template:
    metadata:
      labels:
        app: ai-research-copilot
    spec:
      containers:
      - name: app
        image: ai-research-copilot:latest
        ports:
        - containerPort: 8501
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: openai-api-key
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
---
apiVersion: v1
kind: Service
metadata:
  name: ai-research-copilot-service
spec:
  selector:
    app: ai-research-copilot
  ports:
  - port: 80
    targetPort: 8501
  type: LoadBalancer
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `OPENAI_API_KEY` | OpenAI API key | - | Yes |
| `EMBEDDING_MODEL` | Embedding model name | `text-embedding-3-small` | No |
| `LLM_MODEL` | LLM model name | `gpt-4o-mini` | No |
| `CHUNK_SIZE` | Text chunk size in tokens | `1000` | No |
| `CHUNK_OVERLAP` | Chunk overlap in tokens | `200` | No |
| `TOP_K` | Number of results to retrieve | `5` | No |
| `VECTOR_DB_PATH` | Vector database path | `data/vector_db` | No |
| `UPLOADS_DIR` | Upload directory | `data/uploads` | No |
| `PROCESSED_DIR` | Processed files directory | `data/processed` | No |

### Database Configuration (PostgreSQL)

```bash
# PostgreSQL with pgvector
DATABASE_URL=postgresql://user:password@localhost:5432/rag_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=rag_db
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=secure_password
```

## 🌐 Cloud Platform Guides

### AWS Deployment

#### ECS with Fargate
```json
{
  "family": "ai-research-copilot",
  "taskRoleArn": "arn:aws:iam::account:role/ecsTaskRole",
  "executionRoleArn": "arn:aws:iam::account:role/ecsTaskExecutionRole",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "512",
  "memory": "1024",
  "containerDefinitions": [{
    "name": "ai-research-copilot",
    "image": "your-account.dkr.ecr.region.amazonaws.com/ai-research-copilot:latest",
    "portMappings": [{
      "containerPort": 8501,
      "protocol": "tcp"
    }],
    "environment": [{
      "name": "OPENAI_API_KEY",
      "value": "your-api-key"
    }]
  }]
}
```

#### Lambda + API Gateway (Serverless)
```python
# lambda_handler.py
import json
from src.query import create_query_manager

def lambda_handler(event, context):
    query_manager = create_query_manager()
    
    body = json.loads(event['body'])
    question = body['question']
    
    result = query_manager.ask_question(question)
    
    return {
        'statusCode': 200,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*'
        },
        'body': json.dumps(result)
    }
```

### Google Cloud Platform

#### Cloud Run
```yaml
# cloudrun.yaml
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: ai-research-copilot
  annotations:
    run.googleapis.com/ingress: all
spec:
  template:
    metadata:
      annotations:
        run.googleapis.com/cpu-throttling: "false"
    spec:
      containerConcurrency: 10
      containers:
      - image: gcr.io/PROJECT_ID/ai-research-copilot
        ports:
        - containerPort: 8501
        env:
        - name: OPENAI_API_KEY
          value: "your-api-key"
        resources:
          limits:
            cpu: "2"
            memory: "4Gi"
```

### Azure Deployment

#### Container Instances
```bash
az container create \
  --resource-group myResourceGroup \
  --name ai-research-copilot \
  --image your-registry/ai-research-copilot:latest \
  --ports 8501 \
  --environment-variables OPENAI_API_KEY=your-key \
  --cpu 2 \
  --memory 4
```

## 🔒 Security Configuration

### HTTPS Setup with Nginx

```nginx
# nginx.conf
server {
    listen 80;
    server_name your-domain.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl;
    server_name your-domain.com;
    
    ssl_certificate /path/to/certificate.pem;
    ssl_certificate_key /path/to/private.key;
    
    location / {
        proxy_pass http://app:8501;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### API Key Management

#### AWS Secrets Manager
```python
import boto3

def get_api_key():
    session = boto3.session.Session()
    client = session.client('secretsmanager', region_name='us-east-1')
    
    response = client.get_secret_value(SecretId='openai-api-key')
    return response['SecretString']
```

#### Kubernetes Secrets
```bash
kubectl create secret generic api-secrets \
  --from-literal=openai-api-key=your-api-key
```

## 📊 Monitoring & Logging

### Health Checks

```python
# health_check.py
import requests

def health_check():
    try:
        response = requests.get('http://localhost:8501/_stcore/health')
        return response.status_code == 200
    except:
        return False
```

### Logging Configuration

```python
# logging_config.py
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
```

### Metrics Collection

```python
# metrics.py
from prometheus_client import Counter, Histogram, start_http_server

REQUEST_COUNT = Counter('requests_total', 'Total requests')
REQUEST_LATENCY = Histogram('request_duration_seconds', 'Request latency')

def track_metrics():
    start_http_server(8000)  # Prometheus metrics endpoint
```

## 🔄 CI/CD Pipeline

### GitHub Actions Deployment

```yaml
# .github/workflows/deploy.yml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v4
    
    - name: Build and push Docker image
      uses: docker/build-push-action@v5
      with:
        push: true
        tags: your-registry/ai-research-copilot:latest
    
    - name: Deploy to production
      run: |
        # Your deployment commands here
        kubectl apply -f k8s/
```

## 🚨 Troubleshooting

### Common Issues

1. **Out of Memory**
   - Increase container memory limits
   - Reduce chunk size and batch processing

2. **API Rate Limits**
   - Implement retry logic with exponential backoff
   - Use caching for repeated queries

3. **Slow Performance**
   - Use faster embedding models
   - Implement connection pooling
   - Add caching layer (Redis)

4. **Database Connection Issues**
   - Check network connectivity
   - Verify credentials and connection strings
   - Monitor connection pool usage

### Debug Commands

```bash
# Check container logs
docker logs ai-research-copilot

# Check resource usage
docker stats

# Test connectivity
curl -f http://localhost:8501/_stcore/health

# Check database connection
psql -h localhost -U rag_user -d rag_db -c "SELECT 1;"
```

## 📈 Scaling Considerations

### Horizontal Scaling
- Use load balancers (Nginx, HAProxy)
- Implement session affinity if needed
- Share vector database across instances

### Vertical Scaling
- Monitor memory usage with large documents
- Scale CPU for embedding generation
- Use GPU instances for faster inference

### Database Scaling
- PostgreSQL read replicas
- Connection pooling (PgBouncer)
- Vector database sharding strategies

## 💰 Cost Optimization

### OpenAI API Costs
- Use smaller embedding models when appropriate
- Implement caching for repeated queries
- Batch embedding generation
- Monitor token usage

### Infrastructure Costs
- Use spot instances for development
- Implement auto-scaling policies
- Optimize container resource requests
- Use reserved instances for production