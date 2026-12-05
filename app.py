import streamlit as st
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title='PL Radar Crypto', page_icon='📡', layout='wide')
BASE = 'https://data-api.binance.vision/api/v3'
STABLE = set('USDC FDUSD TUSD DAI USDP USD1 RLUSD USDE BUSD PYUSD EUR EURI USDS USDG BFUSD USDT USDF AEUR EURC'.split())

def api(path, **params):
    r = requests.get(BASE + path, params=params, timeout=10)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=3600)
def symbols():
    return {s['symbol'] for s in api('/exchangeInfo')['symbols'] if s['status']=='TRADING' and s['quoteAsset']=='USDT' and s.get('isSpotTradingAllowed') and s['baseAsset'] not in STABLE}

@st.cache_data(ttl=55)
def snapshot(count, period):
    allowed = symbols()
    tickers = sorted((x for x in api('/ticker/24hr') if x['symbol'] in allowed), key=lambda x:float(x['quoteVolume']), reverse=True)[:count]
    def worker(x):
        try:
            price = float(x['lastPrice'])
            if period == '24h':
                change = float(x['priceChangePercent'])
            else:
                candles = api('/klines', symbol=x['symbol'], interval=period, limit=2)
                if len(candles)<2: raise ValueError('Histórico insuficiente')
                opening = float(candles[-1][1])
                change = (price/opening-1)*100
            return {'Moeda':x['symbol'], 'Preço USDT':price, 'Variação %':change, 'Volume 24h USDT':float(x['quoteVolume'])}
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(worker,tickers))
    return pd.DataFrame([r for r in rows if r is not None]), len(tickers), datetime.now(ZoneInfo('America/Sao_Paulo')).strftime('%d/%m %H:%M:%S')

st.title('📡 PL Radar Crypto')
st.caption('Binance Spot • somente observação • nenhuma ordem real')
period = st.radio('Período', ['5m','15m','30m','1h','24h'], index=4, horizontal=True)
count = st.selectbox('Moedas por volume negociado em 24h', [10,20,50], index=1)
auto = st.toggle('Atualizar automaticamente a cada 60 segundos', value=True)

@st.fragment(run_every='60s' if auto else None)
def radar():
    if st.button('Atualizar agora'):
        snapshot.clear()
    try:
        with st.spinner('Consultando Binance Spot...'):
            d, total, stamp = snapshot(count, period)
        if d.empty:
            st.error('Nenhuma cotação disponível. Tente novamente.'); return
        st.caption('Consulta: '+stamp+' • horário de Brasília')
        if period != '24h':
            st.caption('Variação desde a abertura da vela atual (ainda em formação).')
        else:
            st.caption('Variação nas últimas 24 horas, janela móvel.')
        up = d[d['Variação %']>0.50].sort_values('Variação %',ascending=False)
        down = d[d['Variação %']<-0.50].sort_values('Variação %')
        flat = len(d)-len(up)-len(down)
        a,b,c = st.columns(3)
        a.metric('🟢 Alta > 0,50%',len(up)); b.metric('🔴 Baixa < −0,50%',len(down)); c.metric('Dentro da faixa',flat)
        st.progress(len(up)/len(d),text=f'{len(up)/len(d):.0%} das moedas consultadas acima de +0,50%')
        if len(d)<total: st.warning(f'{total-len(d)} moedas indisponíveis nesta consulta.')
        fmt = {'Preço USDT':st.column_config.NumberColumn(format='%.8f'),'Variação %':st.column_config.NumberColumn(format='%.3f%%'),'Volume 24h USDT':st.column_config.NumberColumn(format='%.0f')}
        st.subheader('🟢 Altas acima de +0,50%')
        st.dataframe(up,hide_index=True,column_config=fmt,use_container_width=True)
        st.subheader('🔴 Baixas abaixo de −0,50%')
        st.dataframe(down,hide_index=True,column_config=fmt,use_container_width=True)
        st.caption('Movimentos entre −0,50% e +0,50%, inclusive, ficam fora dos rankings.')
        st.caption('Alta e baixa descrevem movimentos observados, não previsões. A amostra inclui apenas pares USDT selecionados por volume.')
    except Exception as e:
        st.error(f'Não foi possível consultar a Binance: {e}')
radar()
