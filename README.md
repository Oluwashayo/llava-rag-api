# LLaVA RAG API

A FastAPI-based application that combines LLaVA (Large Language and Vision Assistant) with RAG (Retrieval-Augmented Generation) for medical image analysis and treatment recommendations.

## Features

- **Medical Image Analysis**: Uses LLaVA to identify skin conditions from images
- **RAG Integration**: Combines image analysis with web search for comprehensive medical insights
- **FastAPI Backend**: RESTful API with automatic documentation
- **Vercel Deployment Ready**: Configured for easy deployment to Vercel

## API Endpoints

### POST `/rag-query`
Analyzes medical images and provides treatment recommendations.

**Request Body:**
```json
{
    "image_b64": "base64_encoded_image",
    "question": "What treatment options are recommended?"
}
```

**Response:**
```json
{
    "answer": "Treatment recommendation based on image analysis and web search"
}
```

### GET `/`
Health check endpoint.

**Response:**
```json
{
    "status": "LLaVA RAG API is running"
}
```

## Environment Variables

Set the following environment variables:

- `TAVILY_API_KEY`: Your Tavily search API key
- `LLAVA_ENDPOINT_URL`: Your LLaVA model endpoint URL
- `HF_TOKEN`: Your Hugging Face API token

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd llava-rag-api
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set environment variables (see above)

4. Run the development server:
```bash
uvicorn app.main:app --reload
```

## Deployment

### Vercel Deployment

The project is configured for Vercel deployment with `vercel.json`. Simply connect your GitHub repository to Vercel for automatic deployments.

### Local Development

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Project Structure

```
llava-rag-api/
├── app/
│   └── main.py          # FastAPI application
├── requirements.txt      # Python dependencies
├── vercel.json          # Vercel deployment config
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## Dependencies

- `fastapi`: Web framework
- `uvicorn`: ASGI server
- `langchain`: LLM framework
- `langchain_core`: Core LangChain components
- `langchain_community`: Community LangChain components
- `tavily-python`: Web search integration
- `requests`: HTTP client
- `python-dotenv`: Environment variable management
- `pydantic`: Data validation

## License

MIT License 