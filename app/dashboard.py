import streamlit as st

def apply_custom_style():
    """
    Injects custom CSS to give the dashboard a premium, modern look.
    Uses glassmorphism, modern typography, and curated color accents.
    """
    st.markdown("""
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
        
        <style>
            /* Apply custom typography */
            html, body, [class*="css"] {
                font-family: 'Outfit', sans-serif;
            }
            
            /* Custom styling for main header */
            .main-title {
                font-weight: 800;
                font-size: 2.8rem;
                background: linear-gradient(135deg, #0D6EFD, #00C9FF);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.5rem;
                text-align: left;
            }
            
            /* Subtitle styling */
            .subtitle {
                font-size: 1.1rem;
                color: #6C757D;
                margin-bottom: 2rem;
            }
            
            /* Glassmorphism metric cards */
            .card {
                background: rgba(255, 255, 255, 0.05);
                border-radius: 12px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                padding: 1.5rem;
                margin: 0.5rem 0;
                backdrop-filter: blur(10px);
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }
            
            .card:hover {
                transform: translateY(-5px);
                box-shadow: 0 8px 20px rgba(13, 110, 253, 0.15);
                border-color: rgba(13, 110, 253, 0.3);
            }
            
            .card-title {
                font-size: 0.95rem;
                color: #A1A8B0;
                text-transform: uppercase;
                letter-spacing: 1px;
                margin-bottom: 0.5rem;
                font-weight: 600;
            }
            
            .card-value {
                font-size: 2rem;
                font-weight: 800;
                color: #FFFFFF;
                margin-bottom: 0.2rem;
            }
            
            .card-desc {
                font-size: 0.8rem;
                color: #6C757D;
            }
            
            /* Alert badges */
            .badge-fraud {
                background-color: #DC3545;
                color: white;
                padding: 4px 8px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 0.75rem;
            }
            
            .badge-normal {
                background-color: #198754;
                color: white;
                padding: 4px 8px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 0.75rem;
            }
            
            /* Sidebar glass styling */
            [data-testid="stSidebar"] {
                background-image: linear-gradient(180deg, #11141A 0%, #1A1F26 100%);
                border-right: 1px solid rgba(255, 255, 255, 0.05);
            }
        </style>
    """, unsafe_allow_html=True)

def render_kpi_card(title: str, value: str, description: str = "", status: str = "primary"):
    """
    Renders an HTML-styled metric KPI card with color-coded status bar.
    Statuses: primary (blue), danger (red), success (green), warning (yellow).
    """
    colors = {
        "primary": "linear-gradient(90deg, #0D6EFD 0%, #00C9FF 100%)",
        "danger": "linear-gradient(90deg, #DC3545 0%, #FF5A79 100%)",
        "success": "linear-gradient(90deg, #198754 0%, #34D399 100%)",
        "warning": "linear-gradient(90deg, #FFC107 0%, #FFE082 100%)"
    }
    border_color = colors.get(status, colors["primary"])
    
    st.markdown(f"""
        <div class="card" style="border-left: 5px solid; border-image: {border_color} 1;">
            <div class="card-title">{title}</div>
            <div class="card-value">{value}</div>
            <div class="card-desc">{description}</div>
        </div>
    """, unsafe_allow_html=True)
