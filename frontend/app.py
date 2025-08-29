import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from streamlit_folium import st_folium

import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import os
import base64
from io import BytesIO

# Set page config
st.set_page_config(
    page_title="Wildfire Detection System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint (would be your Flask backend in production)
API_ENDPOINT = "http://localhost:5000"

# Function to create a download link for dataframes
def get_table_download_link(df, filename, text):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}.csv">{text}</a>'
    return href

# Function to create a download link for plots
def get_figure_download_link(fig, filename, text):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    href = f'<a href="data:image/png;base64,{b64}" download="{filename}.png">{text}</a>'
    return href

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF5733;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #FF8C00;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .metric-container {
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
    }
    .metric-card {
        background-color: white;
        border-radius: 0.5rem;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        margin: 0.5rem;
        text-align: center;
        min-width: 120px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
    }
    .metric-value {
        font-size: 0.9rem;
        color: #6c757d;
    }
    .alert-low {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-moderate {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-extreme {
        background-color: #dc3545;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.markdown("<h1 style='text-align: center;'>🔥 Wildfire Detection</h1>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", [
    "Dashboard", 
    "Risk Map", 
    "Historical Trends", 
    "Fire Simulation", 
    "Alerts & Notifications",
    "Resource Suggestions"
])


# Function to get month and day options
def get_month_day_options():
    months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    days = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun']
    return months, days

# Dashboard page
if page == "Dashboard":
    st.markdown("<h1 class='main-header'>Wildfire Detection Dashboard</h1>", unsafe_allow_html=True)
    
    # Input form
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Input Weather Parameters</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        temp = st.slider("Temperature (°C)", min_value=0, max_value=45, value=25, step=1)
        rh = st.slider("Relative Humidity (%)", min_value=0, max_value=100, value=50, step=1)
    
    with col2:
        wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
        rain = st.slider("Rainfall (mm)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    
    months, days = get_month_day_options()
    current_month = datetime.now().strftime('%b').lower()
    current_day = datetime.now().strftime('%a').lower()
    
    col1, col2 = st.columns(2)
    with col1:
        month = st.selectbox("Month", options=months, index=months.index(current_month) if current_month in months else 0)
    with col2:
        day = st.selectbox("Day", options=days, index=days.index(current_day) if current_day in days else 0)
    
    # Prepare input data
    input_data = {
        'temp': temp,
        'RH': rh,
        'wind': wind,
        'rain': rain,
        'month': month,
        'day': day
    }
    
    if st.button("Predict Fire Risk"):
        try:
            # Make API calls
            prediction_response = requests.post(f"{API_ENDPOINT}/predict", json=input_data)
            risk_response = requests.post(f"{API_ENDPOINT}/risk-score", json=input_data)
            
            if prediction_response.status_code == 200 and risk_response.status_code == 200:
                prediction_data = prediction_response.json()
                risk_data = risk_response.json()
                
                # Store results in session state
                st.session_state.prediction_data = prediction_data
                st.session_state.risk_data = risk_data
                
                # Display results
                st.markdown("</div>", unsafe_allow_html=True)  # Close the input card
                
                # Results section
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown("<h2 class='sub-header'>Prediction Results</h2>", unsafe_allow_html=True)
                
                # Metrics in a row
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div class='metric-label'>Predicted Burned Area</div>
                        <div class='metric-value'>{prediction_data['predicted_burned_area']:.2f} ha</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div class='metric-label'>Risk Score</div>
                        <div class='metric-value'>{risk_data['risk_score']:.1f}/100</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    alert_level = risk_data['alert_level']['level']
                    alert_color = risk_data['alert_level']['color']
                    st.markdown(f"""
                    <div class='metric-card' style='background-color: {alert_color}; color: white;'>
                        <div class='metric-label'>Alert Level</div>
                        <div class='metric-value'>{alert_level.upper()}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Alert message
                alert_class = f"alert-{alert_level}"
                st.markdown(f"""
                <div class='{alert_class}'>
                    <strong>Alert:</strong> {risk_data['alert_level']['message']}
                </div>
                """, unsafe_allow_html=True)
                
                # Risk gauge chart
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = risk_data['risk_score'],
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Fire Risk Score"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': alert_color},
                        'steps': [
                            {'range': [0, 25], 'color': "green"},
                            {'range': [25, 50], 'color': "yellow"},
                            {'range': [50, 75], 'color': "orange"},
                            {'range': [75, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': risk_data['risk_score']
                        }
                    }
                ))
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)  # Close the results card
                
                # Get historical matching data
                historical_response = requests.post(f"{API_ENDPOINT}/historical-matching", json=input_data)
                if historical_response.status_code == 200:
                    historical_data = historical_response.json()
                    
                    st.markdown("<div class='card'>", unsafe_allow_html=True)
                    st.markdown("<h2 class='sub-header'>Similar Historical Conditions</h2>", unsafe_allow_html=True)
                    
                    # Create a DataFrame for display
                    hist_df = pd.DataFrame(historical_data)
                    
                    # Display the table
                    st.dataframe(hist_df)
                    
                    # Add download link
                    st.markdown(get_table_download_link(hist_df, "historical_matches", "Download Historical Matches"), unsafe_allow_html=True)
                    
                    st.markdown("</div>", unsafe_allow_html=True)  # Close the historical card
            else:
                st.error(f"Error: {prediction_response.text if prediction_response.status_code != 200 else risk_response.text}")
        
        except Exception as e:
            st.error(f"Error connecting to the API: {str(e)}")
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the input card if button not clicked

# Risk Map page
elif page == "Risk Map":
    st.markdown("<h1 class='main-header'>Wildfire Risk Map</h1>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Regional Fire Risk Assessment</h2>", unsafe_allow_html=True)
    
    # Create a mock dataset for the risk map
    # In a real application, this would come from your backend or a GIS service
    np.random.seed(42)  # For reproducibility
    
    # Generate a grid of points for Portugal (approximate coordinates)
    lat_min, lat_max = 36.8, 42.2
    lon_min, lon_max = -9.5, -6.2
    
    num_points = 50
    
    # Generate random points
    lats = np.random.uniform(lat_min, lat_max, num_points)
    lons = np.random.uniform(lon_min, lon_max, num_points)
    
    # Generate risk scores with some spatial correlation
    # Higher in the south and east (typically drier)
    risk_scores = []
    for lat, lon in zip(lats, lons):
        # Higher risk in south and east
        base_risk = 50 - (lat - lat_min) * 10 + (lon - lon_min) * 5
        # Add some randomness
        risk = base_risk + np.random.normal(0, 10)
        # Clamp to 0-100
        risk = max(0, min(100, risk))
        risk_scores.append(risk)
    
    # Create a DataFrame
    risk_map_df = pd.DataFrame({
        'latitude': lats,
        'longitude': lons,
        'risk_score': risk_scores
    })
    
    # Create a folium map
    m = folium.Map(location=[(lat_min + lat_max) / 2, (lon_min + lon_max) / 2], zoom_start=7)
    
    # Add a heatmap layer
    from folium.plugins import HeatMap
    heat_data = [[row['latitude'], row['longitude'], row['risk_score']] for _, row in risk_map_df.iterrows()]
    HeatMap(
        heat_data,
        radius=15,
        gradient={'0.2': 'blue', '0.4': 'lime', '0.6': 'yellow', '0.8': 'orange', '1.0': 'red'}
    ).add_to(m)
            
    # Display the map
    st_folium(m)
    
    # Add a risk distribution chart
    st.markdown("<h3>Risk Distribution</h3>", unsafe_allow_html=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(risk_map_df['risk_score'], bins=10, kde=True, ax=ax)
    ax.set_xlabel('Risk Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Fire Risk Scores Across the Region')
    st.pyplot(fig)
    
    # Add download link for the risk data
    st.markdown(get_table_download_link(risk_map_df, "risk_map_data", "Download Risk Map Data"), unsafe_allow_html=True)
    st.markdown(get_figure_download_link(fig, "risk_distribution", "Download Risk Distribution Chart"), unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card

# Historical Trends page
elif page == "Historical Trends":
    st.markdown("<h1 class='main-header'>Historical Fire Trends</h1>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Seasonal Fire Patterns</h2>", unsafe_allow_html=True)
    
    try:
        # Get seasonal profile data from API
        response = requests.get(f"{API_ENDPOINT}/seasonal-profile")
        
        if response.status_code == 200:
            seasonal_data = response.json()
            seasonal_df = pd.DataFrame(seasonal_data)
            
            # Create a line chart for seasonal trends
            fig = px.line(
                seasonal_df, 
                x='month', 
                y=['area', 'risk_score', 'temp', 'RH', 'wind', 'rain'],
                title='Seasonal Fire Risk Factors',
                labels={'value': 'Value', 'variable': 'Factor'},
                line_shape='spline'
            )
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Create a heatmap for correlation between factors
            st.markdown("<h3>Correlation Between Factors</h3>", unsafe_allow_html=True)
            
            corr_df = seasonal_df[['area', 'risk_score', 'temp', 'RH', 'wind', 'rain']].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_df, annot=True, cmap='coolwarm', ax=ax)
            ax.set_title('Correlation Between Fire Risk Factors')
            st.pyplot(fig)
            
            # Display the data table
            st.markdown("<h3>Monthly Data</h3>", unsafe_allow_html=True)
            st.dataframe(seasonal_df)
            
            # Add download links
            st.markdown(get_table_download_link(seasonal_df, "seasonal_data", "Download Seasonal Data"), unsafe_allow_html=True)
            st.markdown(get_figure_download_link(fig, "correlation_heatmap", "Download Correlation Heatmap"), unsafe_allow_html=True)
            
        else:
            st.error(f"Error: {response.text}")
    
    except Exception as e:
        st.error(f"Error connecting to the API: {str(e)}")
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card
    
    # Mock time series data
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Historical Fire Incidents</h2>", unsafe_allow_html=True)
    
    # Generate mock historical data
    np.random.seed(42)
    
    # Create date range for the past 5 years
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5*365)
    date_range = pd.date_range(start=start_date, end=end_date, freq='M')
    
    # Generate incident counts with seasonal pattern
    # Higher in summer months (June-September)
    incidents = []
    areas = []
    
    for date in date_range:
        month = date.month
        # Summer months have higher incident rates
        base_incidents = 10 + 20 * (1 if 6 <= month <= 9 else 0.2)
        # Add some randomness
        incident_count = int(np.random.normal(base_incidents, base_incidents * 0.2))
        incidents.append(max(0, incident_count))
        
        # Burned area is related to incident count but with more variability
        base_area = incident_count * 5
        area = np.random.normal(base_area, base_area * 0.5)
        areas.append(max(0, area))
    
    # Create DataFrame
    historical_df = pd.DataFrame({
        'date': date_range,
        'incidents': incidents,
        'burned_area': areas
    })
    
    # Add year and month columns for grouping
    historical_df['year'] = historical_df['date'].dt.year
    historical_df['month'] = historical_df['date'].dt.month
    
    # Create time series chart
    fig = px.line(
        historical_df, 
        x='date', 
        y=['incidents', 'burned_area'],
        title='Historical Fire Incidents and Burned Area',
        labels={'value': 'Value', 'variable': 'Metric'},
        line_shape='spline'
    )
    
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Create monthly average chart
    monthly_avg = historical_df.groupby('month').agg({
        'incidents': 'mean',
        'burned_area': 'mean'
    }).reset_index()
    
    # Map month numbers to names
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_avg['month_name'] = monthly_avg['month'].apply(lambda x: month_names[x-1])
    
    fig = px.bar(
        monthly_avg, 
        x='month_name', 
        y=['incidents', 'burned_area'],
        title='Average Monthly Fire Incidents and Burned Area',
        labels={'value': 'Value', 'variable': 'Metric'},
        barmode='group'
    )
    
    fig.update_layout(height=500, xaxis={'categoryorder': 'array', 'categoryarray': month_names})
    st.plotly_chart(fig, use_container_width=True)
    
    # Add download link
    st.markdown(get_table_download_link(historical_df, "historical_data", "Download Historical Data"), unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card

# Fire Simulation page
elif page == "Fire Simulation":
    st.markdown("<h1 class='main-header'>Fire Spread Simulation</h1>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Simulation Parameters</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        temp = st.slider("Temperature (°C)", min_value=0, max_value=45, value=30, step=1)
        rh = st.slider("Relative Humidity (%)", min_value=0, max_value=100, value=30, step=1)
    
    with col2:
        wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=20.0, value=8.0, step=0.5)
        wind_direction = st.slider("Wind Direction (degrees)", min_value=0, max_value=359, value=90, step=1)
    
    # Prepare input data
    input_data = {
        'temp': temp,
        'RH': rh,
        'wind': wind,
        'wind_direction': wind_direction
    }
    
    if st.button("Run Simulation"):
        try:
            # Make API call to fire simulation endpoint
            response = requests.post(f"{API_ENDPOINT}/fire-simulation", json=input_data)
            
            if response.status_code == 200:
                simulation_data = response.json()
                
                st.markdown("</div>", unsafe_allow_html=True)  # Close the parameters card
                
                # Results section
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown("<h2 class='sub-header'>Simulation Results</h2>", unsafe_allow_html=True)
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div class='metric-label'>Affected Area</div>
                        <div class='metric-value'>{simulation_data['affected_area_percent']:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div class='metric-label'>Max Intensity</div>
                        <div class='metric-value'>{simulation_data['max_intensity']:.1f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div class='metric-card'>
                        <div class='metric-label'>Spread Rate</div>
                        <div class='metric-value'>{simulation_data['base_spread_rate']:.2f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Visualization of fire spread over time
                st.markdown("<h3>Fire Spread Visualization</h3>", unsafe_allow_html=True)
                
                # Create a slider for time selection
                hour = st.slider("Hour", min_value=0, max_value=simulation_data['hours_simulated']-1, value=0)
                
                # Display the selected hour's fire spread
                grid_data = simulation_data['spread_grid'][hour]
                
                # Convert to numpy array for heatmap
                grid_array = np.array(grid_data)
                
                # Create heatmap
                fig, ax = plt.subplots(figsize=(10, 8))
                im = ax.imshow(grid_array, cmap='hot', interpolation='nearest')
                ax.set_title(f'Fire Spread Simulation - Hour {hour+1}')
                
                # Add colorbar
                cbar = fig.colorbar(im, ax=ax)
                cbar.set_label('Fire Intensity')
                
                # Add wind direction arrow
                arrow_length = 1
                dx = arrow_length * np.sin(np.radians(wind_direction))
                dy = arrow_length * np.cos(np.radians(wind_direction))
                
                # Add arrow in the corner
                ax.arrow(
                    grid_array.shape[1] - 3, 
                    grid_array.shape[0] - 3, 
                    dx, 
                    -dy,  # Negative because y-axis is inverted in imshow
                    head_width=0.3, 
                    head_length=0.3, 
                    fc='blue', 
                    ec='blue'
                )
                
                # Add "Wind" text
                ax.text(
                    grid_array.shape[1] - 3 + dx/2, 
                    grid_array.shape[0] - 3 - dy/2, 
                    'Wind', 
                    color='blue', 
                    fontsize=12, 
                    ha='center', 
                    va='center'
                )
                
                st.pyplot(fig)
                
                # Animation of fire spread
                st.markdown("<h3>Fire Spread Animation</h3>", unsafe_allow_html=True)
                
                # Create animated plot using Plotly
                frames = []
                for i, grid in enumerate(simulation_data['spread_grid']):
                    frames.append(go.Frame(
                    data=[go.Heatmap(
                        z=grid,  # heatmap data
                        colorscale='Hot',  # color scale
                        showscale=(i == 0)  # Only show colorbar on first frame
                    )],
                    name=f'Hour {i+1}'
                ))

                fig = go.Figure(
                    data=[go.Heatmap(
                        z=simulation_data['spread_grid'][0],
                        colorscale='Hot',
                        showscale=True
                    )],
                    frames=frames
                )
                
                fig.update_layout(
                    title='Fire Spread Animation',
                    height=600,
                    updatemenus=[{
                        'type': 'buttons',
                        'showactive': False,
                        'buttons': [
                            {
                                'label': 'Play',
                                'method': 'animate',
                                'args': [None, {'frame': {'duration': 500, 'redraw': True}, 'fromcurrent': True}]
                            },
                            {
                                'label': 'Pause',
                                'method': 'animate',
                                'args': [[None], {'frame': {'duration': 0, 'redraw': True}, 'mode': 'immediate'}]
                            }
                        ],
                        'x': 0.1,
                        'y': 0
                    }],
                    sliders=[{
                        'steps': [
                            {
                                'method': 'animate',
                                'label': f'Hour {i+1}',
                                'args': [[f'Hour {i+1}'], {'frame': {'duration': 500, 'redraw': True}, 'mode': 'immediate'}]
                            }
                            for i in range(len(simulation_data['spread_grid']))
                        ],
                        'x': 0.1,
                        'y': 0,
                        'len': 0.9,
                        'currentvalue': {'visible': True, 'prefix': 'Hour: ', 'xanchor': 'right'}
                    }]
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("</div>", unsafe_allow_html=True)  # Close the results card
            else:
                st.error(f"Error: {response.text}")
        
        except Exception as e:
            st.error(f"Error connecting to the API: {str(e)}")
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the parameters card if button not clicked

# Alerts & Notifications page
elif page == "Alerts & Notifications":
    st.markdown("<h1 class='main-header'>Fire Risk Alerts & Notifications</h1>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Current Alert Status</h2>", unsafe_allow_html=True)
    
    # Input form for alert parameters
    col1, col2 = st.columns(2)
    
    with col1:
        temp = st.slider("Temperature (°C)", min_value=0, max_value=45, value=35, step=1)
        rh = st.slider("Relative Humidity (%)", min_value=0, max_value=100, value=20, step=1)
    
    with col2:
        wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=20.0, value=10.0, step=0.5)
        rain = st.slider("Rainfall (mm)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    
    months, days = get_month_day_options()
    current_month = datetime.now().strftime('%b').lower()
    current_day = datetime.now().strftime('%a').lower()
    
    col1, col2 = st.columns(2)
    with col1:
        month = st.selectbox("Month", options=months, index=months.index(current_month) if current_month in months else 0)
    with col2:
        day = st.selectbox("Day", options=days, index=days.index(current_day) if current_day in days else 0)
    
    # Prepare input data
    input_data = {
        'temp': temp,
        'RH': rh,
        'wind': wind,
        'rain': rain,
        'month': month,
        'day': day
    }
    
    if st.button("Generate Alert"):
        try:
            # Make API call to alerts endpoint
            response = requests.post(f"{API_ENDPOINT}/alerts", json=input_data)
            
            if response.status_code == 200:
                alert_data = response.json()
                
                # Store in session state
                st.session_state.alert_data = alert_data
                
                # Display alert
                alert_level = alert_data['alert_level']['level']
                alert_color = alert_data['alert_level']['color']
                alert_message = alert_data['alert_level']['message']
                
                st.markdown(f"""
                <div style='background-color: {alert_color}; color: white; padding: 2rem; border-radius: 0.5rem; margin: 1rem 0;'>
                    <h2 style='margin-top: 0;'>ALERT LEVEL: {alert_level.upper()}</h2>
                    <p style='font-size: 1.2rem;'>{alert_message}</p>
                    <p>Risk Score: {alert_data['risk_score']:.1f}/100</p>
                    <p>Predicted Burned Area: {alert_data['predicted_burned_area']:.2f} ha</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Recommendations
                st.markdown("<h3>Recommended Actions</h3>", unsafe_allow_html=True)
                
                for i, recommendation in enumerate(alert_data['recommendations']):
                    st.markdown(f"- {recommendation}")
                
                import plotly.graph_objects as go

                # Create a gauge chart for risk score
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=alert_data['risk_score'],
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Fire Risk Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': alert_color},
                        'steps': [
                            {'range': [0, 25], 'color': "green"},
                            {'range': [25, 50], 'color': "yellow"},
                            {'range': [50, 75], 'color': "orange"},
                            {'range': [75, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': alert_data['risk_score']
                        }
                    }
                ))

                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error(f"Error: {response.text}")
        
        except Exception as e:
            st.error(f"Error connecting to the API: {str(e)}")
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card
    
    # Historical alerts section
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Alert History</h2>", unsafe_allow_html=True)
    
    # Generate mock historical alerts
    np.random.seed(42)
    
    # Create date range for the past 30 days
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Generate alert levels
    alert_levels = []
    risk_scores = []
    
    for date in date_range:
        # Higher risk in recent days and weekends
        base_risk = 50 + (date - start_date).days / 3
        # Weekend effect
        if date.weekday() >= 5:  # Saturday or Sunday
            base_risk += 10
        # Add some randomness
        risk = base_risk + np.random.normal(0, 15)
        # Clamp to 0-100
        risk = max(0, min(100, risk))
        risk_scores.append(risk)
        
        # Determine alert level
        if risk < 25:
            alert_levels.append("low")
        elif risk < 50:
            alert_levels.append("moderate")
        elif risk < 75:
            alert_levels.append("high")
        else:
            alert_levels.append("extreme")
    
    # Create DataFrame
    alerts_df = pd.DataFrame({
        'date': date_range,
        'risk_score': risk_scores,
        'alert_level': alert_levels
    })
    
    # Create time series chart
    fig = px.line(
        alerts_df, 
        x='date', 
        y='risk_score',
        color='alert_level',
        title='Historical Alert Levels',
        labels={'risk_score': 'Risk Score', 'date': 'Date', 'alert_level': 'Alert Level'},
        color_discrete_map={
            'low': 'green',
            'moderate': 'yellow',
            'high': 'orange',
            'extreme': 'red'
        }
    )
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Display the data table
    st.dataframe(alerts_df)
    
    # Add download link
    st.markdown(get_table_download_link(alerts_df, "alert_history", "Download Alert History"), unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card

# Resource Suggestions page
elif page == "Resource Suggestions":
    st.markdown("<h1 class='main-header'>Resource Allocation Suggestions</h1>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Resource Allocation Based on Risk Assessment</h2>", unsafe_allow_html=True)
    
    # Input form for risk parameters
    col1, col2 = st.columns(2)
    
    with col1:
        risk_score = st.slider("Risk Score", min_value=0, max_value=100, value=75, step=1)
        predicted_area = st.slider("Predicted Burned Area (ha)", min_value=0.0, max_value=100.0, value=25.0, step=0.5)
    
    # Prepare input data
    input_data = {
        'risk_score': risk_score,
        'predicted_area': predicted_area
    }
    
    if st.button("Generate Resource Suggestions"):
        try:
            # Make API call to resource suggestions endpoint
            response = requests.post(f"{API_ENDPOINT}/resource-suggestions", json=input_data)
            
            if response.status_code == 200:
                resource_data = response.json()
                
                # Display resource allocation
                st.markdown(f"""
                <div style='background-color: #f8f9fa; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;'>
                    <h3 style='margin-top: 0;'>Resource Allocation Summary</h3>
                    <p>Total Available Resources: {resource_data['total_available_resources']}</p>
                    <p>Total Allocated Resources: {resource_data['total_allocated_resources']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Create a map with resource allocations
                st.markdown("<h3>Resource Allocation Map</h3>", unsafe_allow_html=True)
                
                # Create a folium map
                locations = [allocation['coordinates'] for allocation in resource_data['resource_allocation']]
                center_lat = sum(loc['lat'] for loc in locations) / len(locations)
                center_lon = sum(loc['lon'] for loc in locations) / len(locations)
                
                m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
                
                # Add markers for each location
                for allocation in resource_data['resource_allocation']:
                    # Determine marker color based on priority
                    if allocation['priority'] == 'High':
                        color = 'red'
                    elif allocation['priority'] == 'Medium':
                        color = 'orange'
                    else:
                        color = 'green'
                    
                    # Create popup content
                    popup_content = f"""
                    <b>{allocation['location']}</b><br>
                    Priority: {allocation['priority']}<br>
                    Risk Factor: {allocation['risk_factor']:.2f}<br>
                    <b>Resources:</b><br>
                    - Firefighters: {allocation['resources']['firefighters']}<br>
                    - Vehicles: {allocation['resources']['vehicles']}<br>
                    - Aircraft: {allocation['resources']['aircraft']}<br>
                    """
                    
                    # Add marker
                    folium.Marker(
                        location=[allocation['coordinates']['lat'], allocation['coordinates']['lon']],
                        popup=folium.Popup(popup_content, max_width=300),
                        icon=folium.Icon(color=color, icon='fire-extinguisher', prefix='fa')
                    ).add_to(m)
                
                # Display the map
                st_folium(m)
                
                # Create a bar chart of resource allocation
                st.markdown("<h3>Resource Allocation by Location</h3>", unsafe_allow_html=True)
                
                # Create DataFrame for visualization
                allocation_df = pd.DataFrame([
                    {
                        'location': a['location'],
                        'firefighters': a['resources']['firefighters'],
                        'vehicles': a['resources']['vehicles'],
                        'aircraft': a['resources']['aircraft'],
                        'priority': a['priority'],
                        'risk_factor': a['risk_factor']
                    }
                    for a in resource_data['resource_allocation']
                ])
                
                # Sort by priority
                allocation_df = allocation_df.sort_values('risk_factor', ascending=False)
                
                # Create stacked bar chart
                fig = px.bar(
                    allocation_df,
                    x='location',
                    y=['firefighters', 'vehicles', 'aircraft'],
                    title='Resource Allocation by Location',
                    labels={'value': 'Number of Resources', 'variable': 'Resource Type'},
                    color_discrete_sequence=['#3498db', '#2ecc71', '#e74c3c'],
                    hover_data=['priority', 'risk_factor']
                )
                
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Display the data table
                st.dataframe(allocation_df)
                
                # Add download link
                st.markdown(get_table_download_link(allocation_df, "resource_allocation", "Download Resource Allocation Data"), unsafe_allow_html=True)
                
            else:
                st.error(f"Error: {response.text}")
        
        except Exception as e:
            st.error(f"Error connecting to the API: {str(e)}")
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card
    
    # Resource optimization section
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Resource Optimization Strategies</h2>", unsafe_allow_html=True)
    
    # Create tabs for different optimization strategies
    tab1, tab2, tab3 = st.tabs(["Cost Optimization", "Response Time Optimization", "Coverage Optimization"])
    
    with tab1:
        st.markdown("""
        ### Cost-Effective Resource Allocation
        
        This strategy focuses on minimizing costs while maintaining adequate fire response capabilities:
        
        - **Personnel Scheduling**: Optimize shift patterns to reduce overtime
        - **Equipment Sharing**: Coordinate equipment sharing between nearby stations
        - **Seasonal Adjustments**: Scale resources based on seasonal risk patterns
        - **Training Efficiency**: Cross-train personnel for multiple roles
        """)
        
        # Create a mock cost optimization chart
        cost_data = {
            'Strategy': ['Current Allocation', 'Optimized Allocation'],
            'Personnel Cost': [500000, 450000],
            'Equipment Cost': [300000, 270000],
            'Operational Cost': [200000, 160000],
            'Total Cost': [1000000, 880000]
        }
        
        cost_df = pd.DataFrame(cost_data)
        
        fig = px.bar(
            cost_df,
            x='Strategy',
            y=['Personnel Cost', 'Equipment Cost', 'Operational Cost'],
            title='Cost Comparison: Current vs. Optimized Allocation',
            labels={'value': 'Cost ($)', 'variable': 'Cost Category'},
            barmode='group'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display savings
        savings = cost_data['Total Cost'][0] - cost_data['Total Cost'][1]
        savings_percent = (savings / cost_data['Total Cost'][0]) * 100
        
        st.markdown(f"""
        <div style='background-color: #d4edda; color: #155724; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;'>
            <h3 style='margin-top: 0;'>Potential Savings</h3>
            <p style='font-size: 1.2rem;'>${savings:,} ({savings_percent:.1f}%)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("""
        ### Response Time Optimization
        
        This strategy focuses on minimizing response time to fire incidents:
        
        - **Strategic Positioning**: Position resources based on historical incident patterns
        - **Traffic Analysis**: Plan routes that avoid traffic congestion
        - **Pre-positioning**: Move resources closer to high-risk areas during peak risk periods
        - **Rapid Deployment Protocols**: Streamline deployment procedures
        """)
        
        # Create a mock response time chart
        response_data = {
            'Location': ['North Ridge', 'East Valley', 'South Plains', 'West Hills', 'Central Forest'],
            'Current Response Time': [12, 15, 18, 10, 14],
            'Optimized Response Time': [8, 10, 12, 7, 9]
        }
        
        response_df = pd.DataFrame(response_data)
        
        fig = px.bar(
            response_df,
            x='Location',
            y=['Current Response Time', 'Optimized Response Time'],
            title='Response Time Comparison: Current vs. Optimized',
            labels={'value': 'Response Time (minutes)', 'variable': 'Scenario'},
            barmode='group'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display improvement
        avg_current = sum(response_data['Current Response Time']) / len(response_data['Current Response Time'])
        avg_optimized = sum(response_data['Optimized Response Time']) / len(response_data['Optimized Response Time'])
        improvement = avg_current - avg_optimized
        improvement_percent = (improvement / avg_current) * 100
        
        st.markdown(f"""
        <div style='background-color: #cce5ff; color: #004085; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;'>
            <h3 style='margin-top: 0;'>Response Time Improvement</h3>
            <p style='font-size: 1.2rem;'>{improvement:.1f} minutes ({improvement_percent:.1f}%)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("""
        ### Coverage Optimization
        
        This strategy focuses on maximizing the coverage area with available resources:
        
        - **Gap Analysis**: Identify areas with insufficient coverage
        - **Resource Distribution**: Distribute resources to maximize coverage
        - **Mobile Units**: Deploy mobile units to cover multiple areas
        - **Mutual Aid Agreements**: Coordinate with neighboring jurisdictions
        """)
        
        # Create a mock coverage map
        st.markdown("#### Coverage Map")
        
        # Generate random points for coverage visualization
        np.random.seed(42)
        
        # Create a base map
        m = folium.Map(location=[40.7128, -74.0060], zoom_start=11)
        
        # Add current coverage circles
        current_stations = [
            {'name': 'Station 1', 'lat': 40.7128, 'lon': -74.0060, 'radius': 3000},
            {'name': 'Station 2', 'lat': 40.7328, 'lon': -73.9860, 'radius': 2500},
            {'name': 'Station 3', 'lat': 40.6928, 'lon': -74.0160, 'radius': 2800}
        ]
        
        for station in current_stations:
            folium.Circle(
                location=[station['lat'], station['lon']],
                radius=station['radius'],
                color='blue',
                fill=True,
                fill_color='blue',
                fill_opacity=0.2,
                popup=f"{station['name']} - Current Coverage"
            ).add_to(m)
            
            folium.Marker(
                location=[station['lat'], station['lon']],
                icon=folium.Icon(color='blue', icon='building', prefix='fa'),
                popup=station['name']
            ).add_to(m)
        
        # Add optimized coverage circles
        optimized_stations = current_stations + [
            {'name': 'Station 4 (New)', 'lat': 40.7228, 'lon': -74.0260, 'radius': 2700},
            {'name': 'Station 5 (New)', 'lat': 40.7028, 'lon': -73.9800, 'radius': 2600}
        ]
        
        for station in optimized_stations[3:]:  # Only new stations
            folium.Circle(
                location=[station['lat'], station['lon']],
                radius=station['radius'],
                color='green',
                fill=True,
                fill_color='green',
                fill_opacity=0.2,
                popup=f"{station['name']} - New Coverage"
            ).add_to(m)
            
            folium.Marker(
                location=[station['lat'], station['lon']],
                icon=folium.Icon(color='green', icon='building', prefix='fa'),
                popup=station['name']
            ).add_to(m)
        
        # Display the map
        st_folium(m)
        
        # Display coverage improvement
        current_coverage = sum(station['radius']**2 for station in current_stations)
        optimized_coverage = sum(station['radius']**2 for station in optimized_stations)
        improvement = (optimized_coverage - current_coverage) / current_coverage * 100
        
        st.markdown(f"""
        <div style='background-color: #d4edda; color: #155724; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0;'>
            <h3 style='margin-top: 0;'>Coverage Improvement</h3>
            <p style='font-size: 1.2rem;'>{improvement:.1f}% increase in coverage area</p>
            <p>Added 2 new stations to cover previously underserved areas</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)  # Close the card

if __name__ == '__main__':
    # This is needed for Streamlit to run
    pass