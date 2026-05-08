import streamlit as st
import pandas as pd
import plotly.express as px
from pipeline import SupportPipeline
from logger import MonitorLogger
from metrics import MetricsManager
from evaluator import Evaluator
import os
from datetime import datetime

# Page Configuration
st.set_page_config(page_title="Amazon Support Monitor", layout="wide")

# Initialize Objects (Reusing the SupportPipeline alias)
logger = MonitorLogger()
metrics_mgr = MetricsManager()
evaluator = Evaluator()
pipeline = SupportPipeline()

# Sidebar
st.sidebar.title("📚 Support Agent")
selection = st.sidebar.radio("Navigation", ["Dashboard", "Try Support Agent", "Guideline Benchmark"])

# Global Logs
df_logs = metrics_mgr.load_logs()

if selection == "Dashboard":
    st.title("🛡️ Amazon Support Guidelines Dashboard")
    st.markdown("Monitoring AI compliance across **Product Listing, Returns, Payments, and Taxes**.")
    
    if df_logs.empty:
        st.warning("No logs found. Run a benchmark or test a query first.")
    else:
        # 1. KPIs
        perf = metrics_mgr.get_performance_metrics(df_logs)
        rel = metrics_mgr.get_reliability_metrics(df_logs)
        qual = metrics_mgr.get_quality_metrics(df_logs)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Support Latency", f"{perf.get('avg_latency', 0):.2f}s")
        col2.metric("Success Rate", f"{rel.get('success_rate', 0)*100:.1f}%")
        col3.metric("Guideline Accuracy", f"{qual.get('avg_feedback', 0):.2f}/1.0")
        col4.metric("Total Queries", rel.get('total_requests', 0))
        
        # 2. Charts
        st.subheader("System Health")
        c1, c2 = st.columns(2)
        
        with c1:
            fig_lat = px.histogram(df_logs, x="total_latency", title="Latency Distribution", 
                                  nbins=15, color_discrete_sequence=['#FF9900'])
            st.plotly_chart(fig_lat, use_container_width=True)
            
        with c2:
            fig_status = px.pie(df_logs, names="status", title="Query Status", 
                               color_discrete_map={'success':'#232F3E', 'failure':'#EF553B'})
            st.plotly_chart(fig_status, use_container_width=True)
            
        # 3. Logs Table
        st.subheader("Trace Logs (Audit Trail)")
        for i, row in df_logs.tail(15).iterrows():
            with st.expander(f"Q: {row['query']} | Result: {row['status']}"):
                st.write(f"**Retrieved Sources:**\n{row['context']}")
                st.write(f"**AI Response:**\n{row['response']}")
                st.write(f"**ID:** `{row['request_id']}`")
                
                # Feedback logic
                if st.button("👍 Verified", key=f"fb_{row['request_id']}"):
                    logger.update_feedback(row['request_id'], 1)
                    st.success("Log verified.")
                    st.rerun()

elif selection == "Try Support Agent":
    st.title("🤖 Live Support Agent")
    st.info("Ask about Product Listings, Returns, Payments, or Taxes.")
    
    example_queries = [
        "What is the referral fee percentage?",
        "How do I manage auto-renewal settings?",
        "What are the image standards for products?",
        "Who is responsible for collecting sales tax?"
    ]
    query = st.selectbox("Example Queries", example_queries)
    custom_query = st.text_input("Or enter your own question:")
    
    selected_query = custom_query if custom_query else query
    
    if st.button("Ask Agent"):
        with st.spinner("Analyzing guidelines..."):
            record = pipeline.run(selected_query)
            logger.log_request(record)
            st.write("### Agent Response")
            st.success(record['response'])
            st.write("### Context Source")
            st.caption(record['context'])

elif selection == "Guideline Benchmark":
    st.title("🧪 Guideline Compliance Benchmark")
    st.write("Evaluate the AI's ability to stick to the Amazon Subscribe guidelines.")
    
    if st.button("Run Full Support Benchmark"):
        with st.spinner("Processing official guidelines..."):
            df_val = pd.read_csv("dataset/validation_set.csv")
            results = evaluator.evaluate_offline(df_val, pipeline)
            for res in results:
                logger.log_request(res)
            st.success(f"Audit completed for {len(results)} guideline cases.")
            st.rerun()
