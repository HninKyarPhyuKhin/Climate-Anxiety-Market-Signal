import dash
from dash import dcc, html
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# Professional color scheme
COLORS = {
    'background': "#b3bbd3",
    'card': '#ffffff',
    'text': '#2d3748',
    'text_light': '#718096',
    'accent': '#2b6cb0',
    'accent_light': '#4299e1',
    'positive': '#38a169',
    'negative': '#e53e3e',
    'border': '#e2e8f0'
}

df = pd.read_csv('data/features/model_ready.csv', parse_dates=['month'])

app = dash.Dash(__name__)
app.title = "Climate Anxiety Market Signal"

app.layout = html.Div(style={
    'backgroundColor': COLORS['background'],
    'fontFamily': 'Segoe UI, Roboto, Helvetica, Arial, sans-serif',
    'color': COLORS['text'],
    'padding': '20px 40px',
    'maxWidth': '1200px',
    'margin': '0 auto',
    'minHeight': '100vh'
}, children=[
    
    html.H1("Climate Anxiety Market Signal Dashboard", 
            style={'textAlign': 'center', 'color': COLORS['accent'], 'marginBottom': '10px'}),
    
    html.P("Predicting commodity movements from climate discourse", 
           style={'textAlign': 'center', 'color': COLORS['text_light'], 'marginBottom': '30px'}),
    
    html.Div(style={
        'backgroundColor': COLORS['card'],
        'padding': '24px',
        'borderRadius': '12px',
        'border': f'1px solid {COLORS["border"]}',
        'marginBottom': '30px',
        'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'
    }, children=[
        html.H3("Project Overview", style={'color': COLORS['accent'], 'marginTop': '0'}),
        html.P("Analyzing the relationship between climate anxiety (from news sentiment and Google Trends) and commodity price movements."),
        html.P("Data sources: NewsAPI, Google Trends, Yahoo Finance"),
    ]),
    
    html.Div([
        html.H3("Climate Anxiety Index Over Time", style={'color': COLORS['accent']}),
        dcc.Graph(
            figure=px.line(df, x='month', y='climate_anxiety_index_mean',
                          title='Monthly Average Climate Anxiety Index',
                          color_discrete_sequence=[COLORS['accent_light']])
            .update_layout(
                plot_bgcolor=COLORS['card'],
                paper_bgcolor=COLORS['card'],
                font_color=COLORS['text']
            )
        )
    ]),
    
    html.Div([
        html.H3("Commodity Prices vs Anxiety", style={'color': COLORS['accent']}),
        dcc.Graph(
            figure=make_subplots(specs=[[{"secondary_y": True}]])
            .add_trace(go.Scatter(x=df['month'], y=df['climate_anxiety_index_mean'],
                                 name='Anxiety Index', line=dict(color=COLORS['negative'])), secondary_y=False)
            .add_trace(go.Scatter(x=df['month'], y=df.get('water_price', df.get('lithium_price')),
                                 name='Commodity Price', line=dict(color=COLORS['accent'])), secondary_y=True)
            .update_layout(
                title_text='Anxiety Index vs Commodity Price',
                plot_bgcolor=COLORS['card'],
                paper_bgcolor=COLORS['card'],
                font_color=COLORS['text']
            )
        )
    ]),
    
    html.Div([
        html.H3("Google Trends: Climate-Related Searches", style={'color': COLORS['accent']}),
        dcc.Graph(
            figure=px.line(df, x='month', 
                          y=[c for c in df.columns if 'trend_' in c and 'lag' not in c][:4],
                          title='Search Interest Over Time',
                          color_discrete_sequence=[COLORS['accent'], COLORS['accent_light'], COLORS['positive'], COLORS['negative']])
            .update_layout(
                plot_bgcolor=COLORS['card'],
                paper_bgcolor=COLORS['card'],
                font_color=COLORS['text']
            )
        )
    ]),
    
    html.Div(style={
        'backgroundColor': COLORS['card'],
        'padding': '24px',
        'borderRadius': '12px',
        'border': f'1px solid {COLORS["border"]}',
        'marginTop': '30px',
        'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'
    }, children=[
        html.H3("Model Performance", style={'color': COLORS['accent'], 'marginTop': '0'}),
        html.P("Note: Models trained with limited 30-day news data. Results improve significantly with 2+ years of Reddit data."),
        html.Table([
            html.Thead(html.Tr([
                html.Th("Commodity", style={'padding': '10px', 'borderBottom': f'2px solid {COLORS["accent"]}', 'textAlign': 'left'}),
                html.Th("Model", style={'padding': '10px', 'borderBottom': f'2px solid {COLORS["accent"]}', 'textAlign': 'left'}),
                html.Th("R² Score", style={'padding': '10px', 'borderBottom': f'2px solid {COLORS["accent"]}', 'textAlign': 'left'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("Water", style={'padding': '8px'}),
                    html.Td("GradientBoosting", style={'padding': '8px'}),
                    html.Td("0.133", style={'padding': '8px', 'color': COLORS['positive'], 'fontWeight': 'bold'})
                ]),
                html.Tr([
                    html.Td("Lithium", style={'padding': '8px'}),
                    html.Td("GradientBoosting", style={'padding': '8px'}),
                    html.Td("-0.642", style={'padding': '8px', 'color': COLORS['negative']})
                ]),
                html.Tr([
                    html.Td("Agriculture", style={'padding': '8px'}),
                    html.Td("GradientBoosting", style={'padding': '8px'}),
                    html.Td("-0.709", style={'padding': '8px', 'color': COLORS['negative']})
                ]),
            ])
        ], style={'width': '100%', 'borderCollapse': 'collapse', 'marginTop': '15px'})
    ]),
    
    html.Div(style={
        'backgroundColor': COLORS['card'],
        'padding': '24px',
        'borderRadius': '12px',
        'border': f'1px solid {COLORS["border"]}',
        'marginTop': '20px',
        'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'
    }, children=[
        html.H3("Key Insights", style={'color': COLORS['accent'], 'marginTop': '0'}),
        html.Ul([
            html.Li("Water-related commodities show weak positive correlation with climate anxiety"),
            html.Li("Google Trends for 'homesteading' and 'off-grid' are top predictive features"),
            html.Li("Model performance limited by short news sentiment time series (30 days)"),
            html.Li("Extending to 2+ years of Reddit data would significantly improve predictions"),
        ])
    ]),
    
    # Footer
    html.Div(style={
        'marginTop': '40px',
        'padding': '20px',
        'borderTop': f'1px solid {COLORS["border"]}',
        'textAlign': 'center',
        'color': COLORS['text_light'],
        'fontSize': '13px'
    }, children=[
        html.P("Built with Python • Dash • Plotly • scikit-learn • Transformers • Pandas"),
        html.P("Data: NewsAPI • Google Trends • Yahoo Finance", style={'marginTop': '4px'})
    ])
])

if __name__ == '__main__':
    app.run(debug=True, port=8050)