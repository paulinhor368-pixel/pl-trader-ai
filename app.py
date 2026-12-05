import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from concurrent.futures import ThreadPoolExecutor

st.set_page_config(page_title='PL Trader AI 7.0',page_icon='📡',layout='wide')
BASE='https://data-api.binance.vision/api/v3'
SEC={'1m':60,'5m':300,'15m':900,'1h':3600}
FEATURES=['rsi','adx','atr_pct','vol','macd_pct','ema_gap','bb','vwap_gap','ret']
NAMES=['EMA','EMA + RSI','MACD + RSI','Rompimento + Volume','VWAP + EMA','Multitemporal','IA Random Forest']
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
    d=load(symbol,tf,days); higher={'1m':'15m','5m':'15m','15m':'1h','1h':'1h'}[tf]
    h=load(symbol,higher,days+2 if days else 0)
    if tf=='1h':
        # Tendência de quatro horas usando apenas blocos completos.
        h=h.copy(); h['group']=h.Time//14400000
        h=h.groupby('group').agg(End=('End','max'),Close=('Close','last'),count=('Close','size')).reset_index(); h=h[h['count']==4].copy()
        h['e9']=h.Close.ewm(span=9,adjust=False).mean(); h['e21']=h.Close.ewm(span=21,adjust=False).mean()
    h=h[['End','e9','e21']].rename(columns={'e9':'higher9','e21':'higher21'})
    return pd.merge_asof(d,h,on='End',direction='backward')

def signals(d,name,model=None):
    trend=(d.adx>=20)&(d.e9>d.e21); cross=(d.e9>d.e21)&(d.e9.shift()<=d.e21.shift())
    if name=='EMA': s=cross
    elif name=='EMA + RSI': s=trend&(d.rsi.between(50,65))
    elif name=='MACD + RSI': s=(d.macd>d.signal)&(d.macd.shift()<=d.signal.shift())&d.rsi.between(50,70)
    elif name=='Rompimento + Volume': s=(d.Close>d.res)&(d.vol>=1.5)
    elif name=='VWAP + EMA': s=trend&(d.Close>d.vwap)
    elif name=='Multitemporal': s=trend&(d.higher9>d.higher21)&d.rsi.between(50,70)
    else:
        s=pd.Series(False,index=d.index); valid=d[FEATURES].notna().all(axis=1)
        if model is not None and valid.any(): s.loc[valid]=model.predict_proba(d.loc[valid,FEATURES])[:,1]>=.60
    s=s.fillna(False)&(d.adx>=20)&(d.atr_pct>0)
    return (s&~s.shift(fill_value=False)).to_numpy()

def fit(d,fee,slip):
    # Rótulo: retorno líquido da abertura seguinte até fechamento cinco velas depois.
    future=d.Close.shift(-5)*(1-fee)*(1-slip)/(d.Open.shift(-1)*(1+slip)/(1-fee))-1
    ok=d[FEATURES].notna().all(axis=1)&future.notna(); y=(future[ok]>0).astype(int)
    if len(y)<200 or y.nunique()<2: return None
    model=RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=30,random_state=42,n_jobs=1)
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

st.title('📡 PL Trader AI 7.0'); st.caption('Binance Spot • laboratório experimental • nenhuma ordem real')
for k,v in [('approved',{}),('paper',{}),('events',[])]:
    if k not in st.session_state: st.session_state[k]=v
page=st.radio('Menu',['Radar','Gráfico','Backtest Pro','Paper Trading','Histórico'],horizontal=True)
if page=='Backtest Pro':
    symbol=st.text_input('Par Binance','BTCUSDT').upper().strip(); tf=st.selectbox('Intervalo',list(SEC),index=1); days=st.selectbox('Dias',[30,60,90],index=2)
    capital=st.number_input('Capital fictício',10.,100000.,100.); exposure=st.slider('Exposição %',5,100,10)/100
    fee=st.number_input('Taxa por lado %',0.,5.,.1)/100; slip=st.number_input('Slippage por lado %',0.,5.,.05)/100
    sm=st.number_input('Stop ATR',.5,10.,2.); tm=st.number_input('Alvo ATR',.5,20.,3.)
    if st.button('Executar walk-forward'):
        st.session_state.approved.pop((symbol,tf),None)
        try:
            with st.spinner('Baixando histórico e validando estratégias...'):
                d=dataset(symbol,tf,days); n=len(d); bounds=[int(n*x) for x in [.4,.55,.7,.85,1]]; rows=[]; curves=[]; selected=[]
                for j in range(4):
                    train=d.iloc[:bounds[j]].reset_index(drop=True); test=d.iloc[bounds[j]:bounds[j+1]].reset_index(drop=True); model=fit(train,fee,slip); candidates=[]
                    for name in NAMES:
                        if name==NAMES[-1] and model is None: continue
                        r,_=simulate(train,signals(train,name,model),capital,fee,slip,exposure,sm,tm); candidates.append((name,r)); rows.append({'Etapa':j+1,'Amostra':'Treino','Estratégia':name,**r})
                    eligible=[(name,r) for name,r in candidates if r['Operações']>=20 and r['Retorno %']>0 and r['PF']>1]
                    if not eligible: selected.append(None); continue
                    name=max(eligible,key=lambda x:x[1]['Retorno %'])[0]; r,curve=simulate(test,signals(test,name,model),capital,fee,slip,exposure,sm,tm); rows.append({'Etapa':j+1,'Amostra':'Validação','Estratégia':name,**r}); curves.append(curve); selected.append((name,r,model))
                st.session_state.results=pd.DataFrame(rows); st.session_state.curves=curves
                # Aprovação conservadora: mesma estratégia selecionada e positiva em todas as quatro janelas.
                passed=all(x is not None and x[1]['Retorno %']>0 and x[1]['Operações']>=10 and x[1]['PF']>1 for x in selected) and len({x[0] for x in selected if x})==1
                if passed:
                    name=selected[-1][0]; st.session_state.approved[(symbol,tf)]={'name':name,'model':selected[-1][2],'fee':fee,'slip':slip,'sm':sm,'tm':tm,'exposure':exposure,'capital':capital,'end':int(d.End.iloc[-1])}
                st.session_state.verdict='Aprovada para simulação' if passed else 'Nenhuma estratégia aprovada'
        except Exception as e: st.error(str(e))
    if 'results' in st.session_state:
        st.info(st.session_state.verdict); st.dataframe(st.session_state.results,hide_index=True); st.download_button('Baixar CSV',st.session_state.results.to_csv(index=False),'backtest.csv')
        for i,c in enumerate(st.session_state.curves): st.caption(f'Janela validada {i+1}'); st.line_chart(c)
    st.caption('Treino expansivo e quatro janelas posteriores. Custos incluem slippage. Não reutilize a validação para ajustar parâmetros.')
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
                    return {'Moeda':s,'Preço':r.Close,'RSI':r.rsi,'ADX':r.adx,'ATR %':r.atr_pct*100,'Volume x':r.vol,'Evento':('Rompimento' if r.Close>r.res else 'Observação') if fresh else 'Atrasado','Operacional':'Consultar Paper Trading' if (s,'1m') in approved and fresh else 'Bloqueado'}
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
    if not st.session_state.approved: st.warning('Nenhuma estratégia aprovada. Execute o backtest primeiro.')
    else:
        key=st.selectbox('Estratégia aprovada',list(st.session_state.approved),format_func=lambda x:' / '.join(x)); cfg=st.session_state.approved[key]; auto=st.toggle('Monitorar a cada 60 segundos')
        @st.fragment(run_every='60s' if auto else None)
        def paper():
            st.button('Consultar nova vela')
            try:
                d=dataset(*key); r=d.iloc[-1]; now=time.time()*1000
                if now-r.End>SEC[key[1]]*1000+60000: st.warning('Dados atrasados'); return
                p=st.session_state.paper.setdefault(key,{'cash':cfg['capital'],'qty':0.,'last':int(r.End),'pending':False,'stop':0.,'target':0.})
                s=signals(d,cfg['name'],cfg['model']); new=d.index[d.End>p['last']].tolist()
                if new and d.End.iloc[new[0]]-p['last']!=SEC[key[1]]*1000: st.error('Lacuna no monitoramento. Simulação suspensa.'); return
                for i in new:
                    u=d.iloc[i]; prev=d.iloc[i-1]; fee=cfg['fee']; slip=cfg['slip']
                    if not p['qty'] and p['pending']:
                        cost=p['cash']*cfg['exposure']; entry=u.Open*(1+slip); p['qty']=cost*(1-fee)/entry; p['cash']-=cost; p['stop']=entry-cfg['sm']*prev.atr; p['target']=entry+cfg['tm']*prev.atr
                        st.session_state.events.append({'Moeda':key[0],'Vela':str(pd.to_datetime(u.Time,unit='ms',utc=True)),'Evento':'Compra simulada','Preço':entry})
                    if p['qty']:
                        price=None
                        if u.Open<=p['stop']: price=u.Open
                        elif u.Open>=p['target']: price=p['target']
                        elif u.Low<=p['stop']: price=p['stop']
                        elif u.High>=p['target']: price=p['target']
                        elif prev.e9<prev.e21: price=u.Close
                        if price is not None:
                            p['cash']+=p['qty']*price*(1-slip)*(1-fee); p['qty']=0.; st.session_state.events.append({'Moeda':key[0],'Vela':str(pd.to_datetime(u.Time,unit='ms',utc=True)),'Evento':'Venda simulada','Preço':price})
                        else: p['stop']=max(p['stop'],u.Close-cfg['sm']*u.atr)
                    p['pending']=bool(s[i]) and not p['qty']; p['last']=int(u.End)
                if not new and not p['qty']: p['pending']=bool(s[-1])
                st.metric('Patrimônio fictício',f"{p['cash']+p['qty']*r.Close*(1-cfg['fee'])*(1-cfg['slip']):.2f} USDT"); st.write('Posição aberta' if p['qty'] else 'Aguardando'); st.write('Sinal para próxima vela' if p['pending'] else 'Sem novo sinal')
            except Exception as e: st.error(str(e))
        paper()
else:
    hist=pd.DataFrame(st.session_state.events); st.dataframe(hist); st.download_button('Exportar CSV',hist.to_csv(index=False),'paper.csv')
st.caption('Histórico e aprovação temporários por sessão. Filtro de ativos não exaustivo. Resultados não garantem lucro futuro.')
