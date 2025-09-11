# Examples

This directory contains example files and demonstrations for the AI Research Copilot.

## 📁 Files

- **`demo_queries.md`**: Comprehensive list of example queries to test with SEC filings
- **`sample_usage.py`**: Python script showing programmatic usage of the core functionality
- **`README.md`**: This file

## 🚀 Quick Start

### 1. Run Sample Usage Script

```bash
python examples/sample_usage.py
```

This script demonstrates:
- Document ingestion
- Querying functionality
- Conversation handling
- Document management
- Batch processing
- Comparative analysis

### 2. Try Demo Queries

After uploading documents via the Streamlit interface, use the queries in `demo_queries.md` to test the system:

```
What are the main business risks mentioned in this filing?
Summarize the company's revenue growth strategy
How did revenue change compared to last year?
```

## 📊 Sample Data

To test the system, you'll need SEC 10-K filing PDFs. You can download them from:

- **SEC EDGAR Database**: https://www.sec.gov/edgar
- **Company Investor Relations**: Most companies provide direct links
- **Financial Data Providers**: Yahoo Finance, Google Finance, etc.

### Recommended Test Documents

Good examples for testing:
- Apple Inc. (AAPL) 10-K
- Microsoft Corporation (MSFT) 10-K  
- Alphabet Inc. (GOOGL) 10-K
- Amazon.com Inc. (AMZN) 10-K

These companies have comprehensive, well-structured filings that work well with the RAG system.

## 🎯 Testing Workflow

1. **Download Sample PDFs**: Get 2-3 recent 10-K filings
2. **Place in Examples Directory**: Save PDFs in this folder
3. **Run Streamlit App**: `streamlit run app.py`
4. **Upload Documents**: Use the Upload tab to process PDFs
5. **Test Queries**: Try queries from `demo_queries.md`
6. **Compare Results**: Upload multiple companies and compare

## 💡 Tips for Best Results

### Document Selection
- Use recent filings (within 1-2 years)
- Choose companies from different industries
- Ensure PDFs are text-searchable (not scanned images)

### Query Strategies
- Start with broad questions, then get specific
- Ask for numerical data and metrics
- Request comparisons between time periods
- Use follow-up questions for deeper analysis

### Performance Testing
- Test with different document sizes
- Try various query types (risks, strategy, financials)
- Compare response quality across different companies
- Monitor response times and accuracy

## 🔧 Customization

### Adding New Query Templates

Edit `demo_queries.md` to add industry-specific or use-case-specific query templates.

### Extending Sample Usage

Modify `sample_usage.py` to add:
- Custom ingestion workflows
- Specialized query patterns
- Performance benchmarking
- Integration examples

## 📈 Performance Benchmarks

When testing, consider measuring:
- **Ingestion Speed**: Time to process documents
- **Query Response Time**: Time to generate answers
- **Answer Quality**: Relevance and accuracy of responses
- **Source Attribution**: Quality of cited sources

## 🐛 Troubleshooting

### Common Issues

**"No documents found"**
- Ensure documents are properly uploaded and processed
- Check for PDF extraction errors
- Verify embedding generation completed

**Poor answer quality**
- Try more specific questions
- Check if document contains relevant information
- Adjust chunk size in configuration

**Slow performance**
- Use smaller documents for testing
- Consider using faster embedding models
- Monitor system resources

### Debug Mode

Enable debug logging by setting environment variable:
```bash
export STREAMLIT_LOGGER_LEVEL=debug
```

## 📞 Getting Help

If you encounter issues:
1. Check the main README.md troubleshooting section
2. Review error messages in console output
3. Verify API keys and configuration
4. Test with the basic functionality script first