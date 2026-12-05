import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="PL Trader AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 PL Trader AI")
st.caption("Inteligência de mercado | Scalping B3")

ativo = st.selectbox(
    "Escolha uma ação",
    ["PETR4", "VALE3", "ITUB4", "BBAS3", "BBDC4"]
)

tempo = st.selectbox(
    "Tempo gráfico",
    ["1m", "5m", "15m"]
)

st.warning("Dados podem estar atrasados. Uso experimental.")

if st.button("🔄 Analisar mercado"):
    try:
        df = yf.Ticker(ativo + ".SA").history(
            period="5d",
            interval=tempo
        )

        if len(df) < 30:
            st.error("Dados insuficientes.")
            st.stop()

        df["EMA9"] = df["Close"].ewm(
            span=9, adjust=False
        ).mean()

        df["EMA21"] = df["Close"].ewm(
            span=21, adjust=False
        ).mean()

        delta = df["Close"].diff()
        ganho = delta.clip(lower=0).ewm(
            alpha=1/14, adjust=False
        ).mean()
        perda = (-delta.clip(upper=0)).ewm(
            alpha=1/14, adjust=False
        ).mean()

        df["RSI"] = 100 - (100 / (1 + ganho / perda))

        ultimo = df.iloc[-1]
        preco = float(ultimo["Close"])
        rsi = float(ultimo["RSI"])

        st.metric("Último preço", f"R$ {preco:.2f}")
        st.metric("RSI", f"{rsi:.2f}")
        st.write("Última cotação:", str(df.index[-1]))

        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Velas"
        ))

        fig.add_trace(go.Scatter(
            x=df.index,
            y=df["EMA9"],
            name="EMA 9"
        ))

        fig.add_trace(go.Scatter(
            x=df.index,
            y=df["EMA21"],
            name="EMA 21"
        ))

        fig.update_layout(
            template="plotly_dark",
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Radar de tendências")

        if ultimo["EMA9"] > ultimo["EMA21"] and 50 < rsi < 70:
            st.success("🟢 Tendência de alta")

        elif ultimo["EMA9"] < ultimo["EMA21"] and 30 < rsi < 50:
            st.error("🔴 Tendência de baixa")

        else:
            st.info("🟡 Aguardar confirmação")

        st.caption("Análise experimental por indicadores técnicos.")

    except Exception as erro:
        st.error(f"Falha ao obter dados: {erro}")
