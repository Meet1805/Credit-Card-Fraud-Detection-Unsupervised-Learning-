import time
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path
from src.utils import load_config
from api.services.model_service import ModelManager

config = load_config()

def show_page():
    st.markdown('<h1 class="main-title">Live Transaction Monitor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Simulate real-time financial transaction streams and monitor active fraud alerts.</p>', unsafe_allow_html=True)
    
    model_choice = st.session_state["model_choice"]
    
    # Check if sample data exists
    sample_path = Path(config["paths"]["sample_data_path"])
    if not sample_path.exists():
        st.warning("⚠️ **Sample Data Missing**: Cannot run simulation without sample transactions. "
                   "Please train the system first or run the data loader to generate samples.")
        return
        
    df_sample = pd.read_csv(sample_path)
    
    st.markdown("### Simulation Controller")
    col_c1, col_c2, col_c3 = st.columns([1, 1, 2])
    
    with col_c1:
        stream_speed = st.slider("Simulation Speed (sec)", 0.2, 2.0, 0.5, step=0.1)
    with col_c2:
        max_rows = st.number_input("Max Transactions", min_value=10, max_value=100, value=30)
    with col_c3:
        st.write("")
        st.write("")
        start_sim = st.button("▶️ Start Live Stream", use_container_width=True)
        
    # Placeholders for live updates
    st.markdown("---")
    
    # Alert banner placeholder
    alert_placeholder = st.empty()
    
    # KPI metrics row
    kpi_cols = st.columns(4)
    processed_val = kpi_cols[0].empty()
    normal_val = kpi_cols[1].empty()
    fraud_val = kpi_cols[2].empty()
    threat_val = kpi_cols[3].empty()
    
    # Chart and Log placeholders
    col_l1, col_l2 = st.columns([3, 2])
    with col_l1:
        st.markdown("#### Anomaly Score Rolling Feed")
        chart_placeholder = st.empty()
    with col_l2:
        st.markdown("#### Live Threat Log Ledger")
        ledger_placeholder = st.empty()
        
    if start_sim:
        manager = ModelManager()
        
        # Keep track of rolling scores and transactions
        history = []
        counts = {"processed": 0, "normal": 0, "fraud": 0}
        
        # Scroll through sample transactions
        for idx in range(min(max_rows, len(df_sample))):
            row_df = df_sample.iloc[[idx]]
            
            # Predict
            results = manager.predict(row_df, model_type=model_choice)
            is_anomaly = results["predictions"][0]
            score = results["scores"][0]
            
            # Update counters
            counts["processed"] += 1
            if is_anomaly == 1:
                counts["fraud"] += 1
            else:
                counts["normal"] += 1
                
            # Log history
            tx_record = {
                "Time": int(row_df["Time"].values[0]),
                "Amount": float(row_df["Amount"].values[0]),
                "Anomaly Score": score,
                "Status": "🚩 FRAUD" if is_anomaly == 1 else "✅ NORMAL"
            }
            history.append(tx_record)
            
            # Keep history to last 30
            if len(history) > 30:
                history.pop(0)
                
            # 1. Update KPI widgets
            processed_val.metric("Processed", f"{counts['processed']}")
            normal_val.metric("Normal Checked", f"{counts['normal']}")
            fraud_val.metric("Fraud Alarms", f"{counts['fraud']}")
            threat_percent = (counts['fraud'] / counts['processed']) * 100
            threat_val.metric("Active Threat Rate", f"{threat_percent:.1f}%")
            
            # 2. Update Alert banner if fraud detected
            if is_anomaly == 1:
                alert_placeholder.markdown(f"""
                    <div style="background-color: rgba(220, 53, 69, 0.25); border: 2px solid #DC3545; padding: 15px; border-radius: 8px; margin-bottom: 15px; animation: blinker 1s linear infinite; text-align: center;">
                        <span style="color: #DC3545; font-weight: bold; font-size: 1.2rem;">⚠️ EMERGENCY ALARM: SUSPECTED FRAUDULENT CHARGE IDENTIFIED ⚠️</span><br/>
                        <span style="color: #FFFFFF; font-size: 0.95rem;">Amount: ${tx_record['Amount']:.2f} | Risk Factor: {score*100:.2f}%</span>
                    </div>
                """, unsafe_allow_html=True)
            else:
                alert_placeholder.empty()
                
            # 3. Update Rolling chart using Plotly
            hist_df = pd.DataFrame(history)
            fig = px.line(
                hist_df,
                y="Anomaly Score",
                markers=True,
                range_y=[0.0, 1.05],
                title="Real-Time Risk Profile Trend",
                color_discrete_sequence=["#0D6EFD"]
            )
            # Add horizontal line at 0.5 threat threshold
            fig.add_hline(y=0.5, line_dash="dash", line_color="#DC3545", annotation_text="Threat Limit (50%)")
            chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            # 4. Update Ledger log as scrolling HTML table
            ledger_html = """
            <div style="height: 350px; overflow-y: scroll; border: 1px solid rgba(255,255,255,0.05); border-radius: 4px; padding: 10px; background-color: #11141A;">
                <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 0.85rem;">
                    <thead>
                        <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); color: #A1A8B0;">
                            <th style="padding: 6px;">Time</th>
                            <th style="padding: 6px;">Amount</th>
                            <th style="padding: 6px;">Risk</th>
                            <th style="padding: 6px;">Status</th>
                        </tr>
                    </thead>
                    <tbody>
            """
            
            # Print list in reverse order (newest first)
            for item in reversed(history):
                badge_style = "badge-fraud" if "FRAUD" in item["Status"] else "badge-normal"
                status_badge = f"<span class='{badge_style}'>{item['Status']}</span>"
                
                ledger_html += f"""
                    <tr style="border-bottom: 1px solid rgba(255,255,255,0.05); color: #FFFFFF;">
                        <td style="padding: 8px;">{item['Time']}</td>
                        <td style="padding: 8px;">${item['Amount']:.2f}</td>
                        <td style="padding: 8px;">{item['Anomaly Score'] * 100:.1f}%</td>
                        <td style="padding: 8px;">{status_badge}</td>
                    </tr>
                """
                
            ledger_html += """
                    </tbody>
                </table>
            </div>
            """
            ledger_placeholder.markdown(ledger_html, unsafe_allow_html=True)
            
            # Delay to simulate speed
            time.sleep(stream_speed)
            
        st.success("Live simulation stream completed.")
    else:
        st.info("Click 'Start Live Stream' above to launch the simulated feed.")
