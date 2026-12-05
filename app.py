import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(page_title='PL Trader AI 8.0 PRO',page_icon='📡',layout='wide')
BASE='https://data-api.binance.vision/api/v3'
SEC={'1m':60,'3m':180,'5m':300,'15m':900,'30m':1800,'1h':3600}
FEATURES=['rsi','adx','atr_pct','vol','macd_pct','ema_gap','bb','vwap_gap','ret']
NAMES=['EMA','EMA + RSI','MACD + RSI','Rompimento + Volume','VWAP + EMA','Multitemporal','IA Random Forest','IA Gradient Boosting']
EXCLUDE=set('USDC FDUSD TUSD DAI USDP USD1 RLUSD USDE BUSD PYUSD EUR EURI USDS USDG BFUSD U RWUSD USDD USDJ USDQ USDT USDF USDTB AEUR EURC XAUT PAXG WBTC WETH'.split())
def api(path,**params):
    r=requests.get(BASE+path,params=params,timeout=20)
    r.raise_for_status()
    return r.json()
@st.cache_data(ttl=300)
def universe():
    allowed={s['symbol'] for s in api('/exchangeInfo')['symbols'] if s['status']=='TRADING' and s['quoteAsset']=='USDT' and s.get('isSpotTradingAllowed') and s['baseAsset'] not in EXCLUDE}
    return [x['symbol'] for x in sorted(api('/ticker/24hr'),key=lambda x:float(x['quoteVolume']),reverse=True) if x['symbol'] in allowed][:50]
def indicators(d):
    c=d.Close; h=d.High; l=d.Low
    d['e9']=c.ewm(span=9,adjust=False).mean(); d['e21']=c.ewm(span=21,adjust=False).mean()
    delta=c.diff(); g=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); p=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    d['rsi']=100-100/(1+g/p); d.loc[(g==0)&(p==0),'rsi']=50
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    d['atr']=tr.ewm(alpha=1/14,adjust=False).mean(); d['atr_pct']=d.atr/c
    up=h.diff(); down=-l.diff(); plus=up.where((up>down)&(up>0),0); minus=down.where((down>up)&(down>0),0)
    a=plus.ewm(alpha=1/14,adjust=False).mean()/d.atr; b=minus.ewm(alpha=1/14,adjust=False).mean()/d.atr
    d['adx']=(100*(a-b).abs()/(a+b).replace(0,np.nan)).ewm(alpha=1/14,adjust=False).mean()
    d['macd']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d['signal']=d.macd.ewm(span=9,adjust=False).mean(); d['macd_pct']=(d.macd-d.signal)/c
    d['vwap']=d.Quote.rolling(60).sum()/d.Volume.rolling(60).sum(); d['vwap_gap']=c/d.vwap-1; d['ema_gap']=d.e9/d.e21-1
    m=c.rolling(20).mean(); sd=c.rolling(20).std(); d['upper']=m+2*sd; d['lower']=m-2*sd; d['bb']=(c-m)/sd
    d['vol']=d.Volume/d.Volume.shift().rolling(20).mean(); d['res']=h.shift().rolling(20).max(); d['sup']=l.shift().rolling(20).min(); d['ret']=c.pct_change()
    return d.replace([np.inf,-np.inf],np.nan)
@st.cache_data(ttl=60,max_entries=100)
def load(symbol,tf,days=0):
    now=int(time.time()*1000); step=SEC[tf]*1000; raw=[]
    start=now-days*86400000-250*step if days else now-250*step
    cursor=start
    while cursor<now:
        batch=api('/klines',symbol=symbol,interval=tf,startTime=cursor,endTime=now,limit=1000)
        if not batch: break
        raw.extend(batch); cursor=int(batch[-1][0])+step
        if len(batch)<1000: break
        time.sleep(.12)
    d=pd.DataFrame(raw,columns=['Time','Open','High','Low','Close','Volume','End','Quote','Trades','Buy','BuyQuote','Ignore'])
    for col in ['Open','High','Low','Close','Volume','Quote']: d[col]=pd.to_numeric(d[col])
    d=d[d.End<now].drop_duplicates('Time').sort_values('Time').reset_index(drop=True)
    if len(d)<100 or (d.Time.diff().dropna()!=step).any(): raise ValueError('Histórico insuficiente ou com lacunas')
    if days and (d.Time.iloc[0]>now-days*86400000 or now-d.End.iloc[-1]>2*step): raise ValueError('Período incompleto')
    d=indicators(d)
    return d[d.Time>=now-days*86400000].reset_index(drop=True) if days else d

def dataset(symbol,tf,days=0):
    d=load(symbol,tf,days); higher={'1m':'15m','3m':'15m','5m':'15m','15m':'1h','30m':'1h','1h':'1h'}[tf]
    h=load(symbol,higher,days+2 if days else 0)
    if tf=='1h':
        # Tendência de quatro horas usando apenas blocos completos.
        h=h.copy(); h['group']=h.Time//14400000
        h=h.groupby('group').agg(End=('End','max'),Close=('Close','last'),count=('Close','size')).reset_index(); h=h[h['count']==4].copy()
        h['e9']=h.Close.ewm(span=9,adjust=False).mean(); h['e21']=h.Close.ewm(span=21,adjust=False).mean()
    h=h[['End','e9','e21']].rename(columns={'e9':'higher9','e21':'higher21'})
    return pd.merge_asof(d,h,on='End',direction='backward')

def signals(d,name,model=None,threshold=.5):
    trend=(d.adx>=20)&(d.e9>d.e21); cross=(d.e9>d.e21)&(d.e9.shift()<=d.e21.shift())
    if name=='EMA': s=cross
    elif name=='EMA + RSI': s=trend&(d.rsi.between(50,65))
    elif name=='MACD + RSI': s=(d.macd>d.signal)&(d.macd.shift()<=d.signal.shift())&d.rsi.between(50,70)
    elif name=='Rompimento + Volume': s=(d.Close>d.res)&(d.vol>=1.5)
    elif name=='VWAP + EMA': s=trend&(d.Close>d.vwap)
    elif name=='Multitemporal': s=trend&(d.higher9>d.higher21)&d.rsi.between(50,70)
    else:
        s=pd.Series(False,index=d.index); valid=d[FEATURES].notna().all(axis=1)
        if model is not None and valid.any(): s.loc[valid]=model.predict_proba(d.loc[valid,FEATURES])[:,1]>=threshold
    s=s.fillna(False)&(d.adx>=20)&(d.atr_pct>0)
    return (s&~s.shift(fill_value=False)).to_numpy()

def fit(d,fee,slip,name):
    # Rótulo: retorno líquido da abertura seguinte até fechamento cinco velas depois.
    future=d.Close.shift(-5)*(1-fee)*(1-slip)/(d.Open.shift(-1)*(1+slip)/(1-fee))-1
    ok=d[FEATURES].notna().all(axis=1)&future.notna(); y=(future[ok]>0).astype(int)
    if len(y)<200 or y.nunique()<2: return None
    model=RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=30,random_state=42,n_jobs=1) if name=="IA Random Forest" else HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=42)
    return model.fit(d.loc[ok,FEATURES],y)

def simulate(d,s,capital,fee,slip,exposure,stop_mult,target_mult):
    cash=capital; qty=0.; cost=0.; stop=target=0.; trades=[]; curve=[capital]; costs=0.
    def close(price):
        nonlocal cash,qty,costs
        gross=qty*price; net=gross*(1-slip)*(1-fee); costs+=gross-net; cash+=net; trades.append(net-cost); qty=0.
    for i,r in enumerate(d.itertuples(index=False)):
        if i==0: continue
        if qty==0 and s[i-1] and np.isfinite(d.atr.iloc[i-1]):
            cost=cash*exposure; entry=r.Open*(1+slip); qty=cost*(1-fee)/entry; cash-=cost; costs+=cost-qty*r.Open
            dist=d.atr.iloc[i-1]; stop=entry-stop_mult*dist; target=entry+target_mult*dist
        if qty:
            if r.Open<=stop: close(r.Open)
            elif r.Open>=target: close(target)
            elif r.Low<=stop: close(stop)
            elif r.High>=target: close(target)
            elif d.e9.iloc[i-1]<d.e21.iloc[i-1]: close(r.Close)
            else: stop=max(stop,r.Close-stop_mult*r.atr) if np.isfinite(r.atr) else stop
        curve.append(cash+qty*r.Close*(1-slip)*(1-fee))
    if qty: close(d.Close.iloc[-1]); curve[-1]=cash
    a=np.array(curve); wins=sum(x>0 for x in trades); losses=-sum(x for x in trades if x<0); gains=sum(x for x in trades if x>0)
    return {'Retorno %':(cash/capital-1)*100,'Operações':len(trades),'Acerto %':100*wins/len(trades) if trades else 0,'Drawdown %':100*np.min(a/np.maximum.accumulate(a)-1),'PF':gains/losses if losses else (float('inf') if gains else 0),'Custos USDT':costs,'Saldo':cash},curve

# Futures: somente dados públicos; independente da validação Spot.
FBASE='https://fapi.binance.com'
def fapi(path, **params):
    r=requests.get(FBASE+path,params=params,timeout=12)
    r.raise_for_status(); return r.json()
@st.cache_data(ttl=300)
def funiverse():
    allowed={s['symbol'] for s in fapi('/fapi/v1/exchangeInfo')['symbols'] if s['status']=='TRADING' and s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT'}
    return [x['symbol'] for x in sorted(fapi('/fapi/v1/ticker/24hr'),key=lambda x:float(x['quoteVolume']),reverse=True) if x['symbol'] in allowed][:50]
@st.cache_data(ttl=20,max_entries=200)
def fload(symbol,tf):
    raw=fapi('/fapi/v1/klines',symbol=symbol,interval=tf,limit=250)
    d=pd.DataFrame(raw,columns=['Time','Open','High','Low','Close','Volume','End','Quote','Trades','Buy','BuyQuote','Ignore'])
    for c in ['Open','High','Low','Close','Volume','Quote','Buy']: d[c]=pd.to_numeric(d[c])
    d=d[d.End<int(time.time()*1000)].sort_values('Time').reset_index(drop=True)
    if len(d)<100 or (d.Time.diff().dropna()!=SEC[tf]*1000).any(): raise ValueError('Velas insuficientes ou com lacunas')
    return indicators(d)
def fscan(symbol,tf):
    d=fload(symbol,tf); r=d.iloc[-1]; p=d.iloc[-2]
    if not np.isfinite([r.rsi,r.adx,r.atr,r.vol,r.macd,r.signal,r.e9,r.e21]).all(): raise ValueError('Indicadores indisponíveis')
    fresh=0<=time.time()*1000-r.End<=SEC[tf]*1000+30000
    long=[r.e9>r.e21,r.macd>r.signal,50<r.rsi<70,r.adx>=20,r.vol>=1]
    short=[r.e9<r.e21,r.macd<r.signal,30<r.rsi<50,r.adx>=20,r.vol>=1]
    event='LONG' if all(long) else 'SHORT' if all(short) else 'Aguardar'
    if not fresh: event='Dados atrasados'
    return {'Moeda':symbol,'Preço':r.Close,'Tendência':'Alta' if r.e9>r.e21 else 'Baixa' if r.e9<r.e21 else 'Neutra','LONG critérios':sum(long),'SHORT critérios':sum(short),'Evento':event,'RSI':round(r.rsi,2),'ADX':round(r.adx,2),'Volume x':round(r.vol,2),'ATR %':round(r.atr_pct*100,3),'Compra agressora %':round(100*r.Buy/r.Volume,2) if r.Volume else None,'Vela':int(r.End)},d,long,short

def futures_page():
    st.subheader('Binance Futures USDT-M — radar experimental')
    st.warning('Sinais técnicos NÃO VALIDADOS em futuros. Nenhuma ordem é enviada. Pontuação não é probabilidade de lucro.')
    try: symbols=funiverse()
    except Exception as e: st.error(f'API Futures indisponível: {e}. Nenhum sinal gerado.'); return
    if not symbols: st.error('Nenhum contrato disponível'); return
    tf=st.selectbox('Intervalo Futures',list(SEC),index=1)
    count=st.selectbox('Contratos no radar',[5,10,20,50],index=1)
    symbol=st.selectbox('Detalhes do contrato',symbols)
    auto=st.toggle('Atualizar Futures a cada 30 segundos',value=True)
    if 'f_events' not in st.session_state: st.session_state.f_events={}
    @st.fragment(run_every='30s' if auto else None)
    def panel():
        st.button('Consultar Futures agora')
        rows=[]; details={}
        for s in dict.fromkeys([symbol]+symbols[:count]):
            try:
                result=fscan(s,tf); row=result[0]; rows.append(row); details[s]=result
                if row['Evento'] in ('LONG','SHORT'):
                    key=(s,tf,row['Vela'],row['Evento']); st.session_state.f_events.setdefault(key,{**row,'Intervalo':tf})
            except Exception as e: rows.append({'Moeda':s,'Evento':'Indisponível','Erro':str(e)})
        st.caption('Consulta '+pd.Timestamp.now(tz='America/Sao_Paulo').strftime('%H:%M:%S'))
        table=pd.DataFrame(rows); st.dataframe(table.drop(columns=['Vela'],errors='ignore'),hide_index=True)
        for row in rows:
            if row['Evento'] in ('LONG','SHORT'): st.info(f"{row['Moeda']} | {row['Evento']} experimental | {tf}")
        if symbol in details:
            row,d,l,s=details[symbol]; r=d.iloc[-1]
            st.metric('Último fechamento USDT',f'{r.Close:.8g}')
            st.write('Estado:',row['Evento'],'| Tendência:',row['Tendência'])
            st.caption('Fechamento: '+str(pd.to_datetime(r.End,unit='ms',utc=True).tz_convert('America/Sao_Paulo')))
            st.dataframe(pd.DataFrame({'Critério':['EMA 9/21','MACD','RSI','ADX ≥ 20','Volume ≥ média'],'LONG':l,'SHORT':s}),hide_index=True)
            st.caption('Critérios simultâneos; sem cruzamento obrigatório. Não representam probabilidade.')
            if row['Evento'] in ('LONG','SHORT'):
                direction=1 if row['Evento']=='LONG' else -1
                st.write('Referência hipotética (fechamento):',r.Close,'| Stop simulado:',r.Close-direction*2*r.atr,'| Alvo simulado:',r.Close+direction*3*r.atr)
            fig=go.Figure(go.Candlestick(x=pd.to_datetime(d.Time,unit='ms',utc=True),open=d.Open,high=d.High,low=d.Low,close=d.Close))
            for c in ['e9','e21']: fig.add_scatter(x=pd.to_datetime(d.Time,unit='ms',utc=True),y=d[c],name=c)
            fig.update_layout(xaxis_rangeslider_visible=False,height=400); st.plotly_chart(fig,use_container_width=True)
        hist=pd.DataFrame(list(st.session_state.f_events.values()))
        st.subheader('Histórico de alertas Futures'); st.dataframe(hist,hide_index=True)
        st.download_button('Baixar alertas Futures',hist.to_csv(index=False),'futures_alertas.csv')
        st.caption('Alertas visuais, por vela fechada, apenas durante a sessão aberta. Sem garantia de entrega. Funding, liquidação e execução real não simulados.')
    panel()

st.title('📡 PL Trader AI 8.0 PRO'); st.caption('Binance Spot e Futures • laboratório experimental • nenhuma ordem real')
for k,v in [('approved',{}),('paper',{}),('events',[])]:
    if k not in st.session_state: st.session_state[k]=v
page=st.radio('Menu',['Futures','Radar','Gráfico','Backtest Pro','Paper Trading','Histórico'],horizontal=True)
if page=='Futures':
    futures_page()
elif page=='Backtest Pro':
    symbols=st.multiselect('Pares Binance',['BTCUSDT','ETHUSDT','SOLUSDT','BNBUSDT','XRPUSDT','ADAUSDT','LINKUSDT','DOGEUSDT'],default=['BTCUSDT'])
    tfs=st.multiselect('Intervalos',list(SEC),default=['15m'])
    days=st.selectbox('Dias',[30,60,90,180],index=2)
    capital=st.number_input('Capital fictício',10.,100000.,100.)
    exposure=st.slider('Exposição %',5,100,10)/100
    fee=st.number_input('Taxa por lado %',0.,5.,.1)/100
    slip=st.number_input('Slippage por lado %',0.,5.,.05)/100
    sm=st.number_input('Stop ATR',.5,10.,2.); tm=st.number_input('Alvo ATR',.5,20.,3.)
    threshold=st.slider('Limiar experimental IA',.30,.90,.50,.05)
    st.caption('Quatro janelas posteriores ao treino expansivo. Todas as estratégias são avaliadas, mesmo quando nenhuma é elegível. Aprovação exige quatro seleções consistentes e positivas. Não reutilize estas janelas para ajustar parâmetros.')
    if st.button('Executar walk-forward'):
        if not symbols or not tfs: st.warning('Selecione moedas e intervalos.')
        else:
            rows=[]; diagnostics=[]; errors=[]; curves={}; progress=st.progress(0)
            combos=[(s,t) for s in symbols for t in tfs]
            for k,(symbol,tf) in enumerate(combos):
                key=(symbol,tf)
                st.session_state.approved.pop(key,None); st.session_state.paper.pop(key,None)
                try:
                    d=dataset(symbol,tf,days); n=len(d); bounds=[int(n*x) for x in [.4,.55,.7,.85,1]]; selected=[]
                    for j in range(4):
                        train=d.iloc[:bounds[j]].reset_index(drop=True); test=d.iloc[bounds[j]:bounds[j+1]].reset_index(drop=True)
                        candidates=[]; validation={}; models={}
                        for name in NAMES:
                            model=fit(train,fee,slip,name) if name.startswith('IA ') else None
                            models[name]=model
                            for sample,part in [('Treino',train),('Validação',test)]:
                                sig=signals(part,name,model,threshold)
                                r,curve=simulate(part,sig,capital,fee,slip,exposure,sm,tm)
                                gross,_=simulate(part,sig,capital,0.,0.,exposure,sm,tm)
                                bh=(part.Close.iloc[-1]*(1-slip)*(1-fee)**2/(part.Open.iloc[0]*(1+slip))-1)*100
                                rows.append({'Moeda':symbol,'Intervalo':tf,'Etapa':j+1,'Amostra':sample,'Estratégia':name,'Início UTC':pd.to_datetime(part.Time.iloc[0],unit='ms',utc=True),'Fim UTC':pd.to_datetime(part.End.iloc[-1],unit='ms',utc=True),**r,'Sem custos %':gross['Retorno %'],'Buy and Hold %':bh,'Sinais':int(sig.sum())})
                                if sample=='Treino': candidates.append((name,r))
                                else: validation[name]=r; curves[(symbol,tf,j+1,name)]=curve
                                if name.startswith('IA '):
                                    valid=part[FEATURES].notna().all(axis=1)
                                    prob=model.predict_proba(part.loc[valid,FEATURES])[:,1] if model is not None and valid.any() else np.array([])
                                    diagnostics.append({'Moeda':symbol,'Intervalo':tf,'Etapa':j+1,'Amostra':sample,'Modelo':name,'Modelo treinado':model is not None,'Linhas válidas':int(valid.sum()),'Prob média':float(prob.mean()) if len(prob) else None,'Prob máxima':float(prob.max()) if len(prob) else None,'Acima limiar':int((prob>=threshold).sum()),'Sinais após filtros':int(sig.sum())})
                        eligible=[(name,r) for name,r in candidates if r['Operações']>=20 and r['Retorno %']>0 and r['PF']>1]
                        name=max(eligible,key=lambda x:x[1]['Retorno %'])[0] if eligible else None
                        selected.append((name,validation[name],models[name]) if name else None)
                    passed=all(x is not None and x[1]['Retorno %']>0 and x[1]['Operações']>=10 and x[1]['PF']>1 for x in selected) and len({x[0] for x in selected if x})==1
                    if passed:
                        name=selected[-1][0]; st.session_state.approved[key]={'name':name,'model':selected[-1][2],'fee':fee,'slip':slip,'sm':sm,'tm':tm,'exposure':exposure,'capital':capital,'threshold':threshold,'end':int(d.End.iloc[-1])}
                except Exception as e: errors.append(f'{symbol} {tf}: {e}')
                progress.progress((k+1)/len(combos))
            st.session_state.results=pd.DataFrame(rows); st.session_state.diag=pd.DataFrame(diagnostics); st.session_state.errors=errors; st.session_state.curves=curves
    if 'results' in st.session_state:
        for error in st.session_state.errors: st.error(error)
        st.info(f'{len(st.session_state.approved)} combinações aprovadas nesta sessão')
        result=st.session_state.results
        if not result.empty:
            st.subheader('Relatório completo'); st.dataframe(result,hide_index=True)
            st.download_button('Baixar CSV',result.to_csv(index=False),'backtest_v8.csv')
            st.subheader('Diagnóstico IA'); st.dataframe(st.session_state.diag,hide_index=True)
            st.download_button('Baixar diagnóstico',st.session_state.diag.to_csv(index=False),'diagnostico.csv')
            st.caption('Ranking descritivo das janelas de validação; não serve para selecionar novamente uma estratégia.')
            val=result[result.Amostra=='Validação']; st.dataframe(val.groupby(['Moeda','Intervalo','Estratégia'])['Retorno %'].mean().sort_values(ascending=False).reset_index(),hide_index=True)
            if st.session_state.curves:
                key=st.selectbox('Curva de validação',list(st.session_state.curves)); st.line_chart(st.session_state.curves[key])
elif page=='Radar':
    count=st.selectbox('Moedas',[10,20,50]); auto=st.toggle('Atualizar a cada 60 segundos')
    @st.fragment(run_every='60s' if auto else None)
    def radar():
        st.button('Atualizar radar')
        def scan(s):
            try:
                r=load(s,'1m').iloc[-1]; fresh=time.time()*1000-r.End<120000
                return {'Moeda':s,'Preço':r.Close,'RSI':r.rsi,'ADX':r.adx,'ATR %':r.atr_pct*100,'Volume x':r.vol,'Evento':('Rompimento' if r.Close>r.res else 'Observação') if fresh else 'Atrasado','Operacional':'Bloqueado' if (s,'1m') not in st.session_state.approved else 'Consultar Paper Trading'}
            except Exception: return {'Moeda':s,'Evento':'Indisponível'}
        try:
            # Threads não acessam estado Streamlit.
            approved=set(st.session_state.approved)
            def worker(s):
                try:
                    r=load(s,'1m').iloc[-1]; fresh=time.time()*1000-r.End<120000
                    return {'Moeda':s,'Preço':r.Close,'RSI':r.rsi,'ADX':r.adx,'ATR %':r.atr_pct*100,'Volume x':r.vol,'Evento':('Rompimento' if r.Close>r.res else 'Observação') if fresh else 'Atrasado','Operacional':'Consultar Paper Trading' if any(k[0]==s for k in approved) and fresh else 'Bloqueado'}
                except Exception: return {'Moeda':s,'Evento':'Indisponível'}
            with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(worker,universe()[:count]))
            st.dataframe(pd.DataFrame(rows),hide_index=True)
        except Exception as e: st.error(str(e))
    radar()
elif page=='Gráfico':
    try:
        symbol=st.selectbox('Moeda',universe()); tf=st.selectbox('Intervalo',list(SEC)); st.button('Atualizar'); d=load(symbol,tf); r=d.iloc[-1]
        st.metric('Preço USDT',r.Close); st.write({'RSI':round(r.rsi,2),'ADX':round(r.adx,2),'ATR':r.atr,'Volume relativo':r.vol})
        fig=go.Figure(go.Candlestick(x=pd.to_datetime(d.Time,unit='ms',utc=True),open=d.Open,high=d.High,low=d.Low,close=d.Close))
        for col in ['e9','e21','vwap','upper','lower']: fig.add_scatter(x=pd.to_datetime(d.Time,unit='ms',utc=True),y=d[col],name=col)
        fig.update_layout(xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.error(str(e))
elif page=='Paper Trading':
    st.caption('Simulação por velas fechadas. Sem execução real. Mantenha esta aba aberta.')
    livre=st.toggle('Modo treinamento livre (não validado)',value=False)
    if livre:
        st.warning('Estratégia NÃO VALIDADA. Somente dinheiro fictício; não use os sinais como recomendação de compra.')
        symbol=st.selectbox('Moeda de treinamento',['BTCUSDT','ETHUSDT','SOLUSDT','BNBUSDT','XRPUSDT','ADAUSDT','LINKUSDT','DOGEUSDT'])
        tf=st.selectbox('Intervalo de treinamento',list(SEC),index=4)
        name=st.selectbox('Estratégia experimental',NAMES[:6])
        key=(symbol,tf)
        cfg={'name':name,'model':None,'fee':.001,'slip':.0005,'sm':2.,'tm':3.,'exposure':.1,'capital':100.,'threshold':.5}
        st.caption('100 USDT fictícios; exposição 10%; taxa 0,10% e slippage 0,05% por lado; stop 2 ATR e alvo 3 ATR.')
    elif not st.session_state.approved:
        st.warning('Nenhuma estratégia aprovada. Ative o treinamento livre para simular.')
    else:
        key=st.selectbox('Estratégia aprovada',list(st.session_state.approved),format_func=lambda x:' / '.join(x)); cfg=st.session_state.approved[key]
    if livre or st.session_state.approved:
        paper_key=('livre',*key,cfg['name']) if livre else key
        if st.button('Reiniciar saldo fictício desta estratégia'):
            st.session_state.paper.pop(paper_key,None)
        auto=st.toggle('Monitorar a cada 60 segundos')
        @st.fragment(run_every='60s' if auto else None)
        def paper():
            st.button('Consultar nova vela')
            try:
                d=dataset(*key); r=d.iloc[-1]; now=time.time()*1000
                if now-r.End>SEC[key[1]]*1000+60000: st.warning('Dados atrasados'); return
                p=st.session_state.paper.setdefault(paper_key,{'cash':cfg['capital'],'qty':0.,'last':int(r.End),'pending':False,'stop':0.,'target':0.})
                s=signals(d,cfg['name'],cfg['model'],cfg['threshold']); new=d.index[d.End>p['last']].tolist()
                if new and d.End.iloc[new[0]]-p['last']!=SEC[key[1]]*1000: st.error('Lacuna no monitoramento. Simulação suspensa.'); return
                for i in new:
                    u=d.iloc[i]; prev=d.iloc[i-1]; fee=cfg['fee']; slip=cfg['slip']
                    if not p['qty'] and p['pending']:
                        cost=p['cash']*cfg['exposure']; entry=u.Open*(1+slip); p['qty']=cost*(1-fee)/entry; p['cash']-=cost; p['stop']=entry-cfg['sm']*prev.atr; p['target']=entry+cfg['tm']*prev.atr
                        st.session_state.events.append({'Modo':'Treinamento não validado' if livre else 'Aprovado','Moeda':key[0],'Intervalo':key[1],'Estratégia':cfg['name'],'Vela':str(pd.to_datetime(u.Time,unit='ms',utc=True)),'Evento':'Compra simulada','Preço':entry,'Quantidade':p['qty'],'Saldo':p['cash']})
                    if p['qty']:
                        price=None
                        if u.Open<=p['stop']: price=u.Open
                        elif u.Open>=p['target']: price=p['target']
                        elif u.Low<=p['stop']: price=p['stop']
                        elif u.High>=p['target']: price=p['target']
                        elif prev.e9<prev.e21: price=u.Close
                        if price is not None:
                            sold=p['qty']; p['cash']+=sold*price*(1-slip)*(1-fee); p['qty']=0.; st.session_state.events.append({'Modo':'Treinamento não validado' if livre else 'Aprovado','Moeda':key[0],'Vela':str(pd.to_datetime(u.Time,unit='ms',utc=True)),'Evento':'Venda simulada','Preço':price,'Quantidade':sold,'Saldo':p['cash'],'Intervalo':key[1],'Estratégia':cfg['name']})
                        else: p['stop']=max(p['stop'],u.Close-cfg['sm']*u.atr)
                    p['pending']=bool(s[i]) and not p['qty']; p['last']=int(u.End)
                if not new and not p['qty']: p['pending']=bool(s[-1])
                st.metric('Patrimônio fictício',f"{p['cash']+p['qty']*r.Close*(1-cfg['fee'])*(1-cfg['slip']):.2f} USDT"); st.write('Posição aberta' if p['qty'] else 'Aguardando'); st.write('Sinal simulado para próxima vela' if p['pending'] else 'Sem novo sinal')
            except Exception as e: st.error(str(e))
        paper()
else:
    hist=pd.DataFrame(st.session_state.events); st.dataframe(hist); st.download_button('Exportar CSV',hist.to_csv(index=False),'paper.csv')
st.caption('Histórico e aprovação temporários por sessão. Filtro de ativos não exaustivo. Resultados não garantem lucro futuro.')
