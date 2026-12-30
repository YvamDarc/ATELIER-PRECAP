"""Exploration en lecture seule. Seules les séries fictives alimentent le HTML."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor
from modeling import DEFAULT_PARAMS, forecast
from data import frame
from pedagogy import labels

def sample():
    rng=np.random.default_rng(42)
    dates=pd.date_range('2026-06-01',periods=35)
    temp=rng.integers(12,29,len(dates))
    event=np.isin(np.arange(35),[2,5,9,13,16,19,21,24,26,30,33]).astype(int)
    weekend=(dates.weekday>=5).astype(int)
    X=np.column_stack([temp,event,weekend])
    y=750+temp*22+event*510+weekend*350+event*weekend*280+rng.integers(-130,131,len(dates))
    return dates,X,y

def flatten(node,out):
    i=node['nodeid']
    if 'leaf' in node:
        out[i]=[node['cover'],node['leaf']]
    else:
        out[i]=[node['cover'],int(node['split'][1:]),node['split_condition'],node['yes'],node['no'],node['gain']]
        for child in node['children']: flatten(child,out)

def train(params):
    _,X,y=sample()
    model=XGBRegressor(**params,objective='reg:squarederror',tree_method='hist',random_state=42,n_jobs=2)
    model.fit(X[:28],y[:28])
    trees=[]
    predictions=np.full(len(y),y[:28].mean(),dtype=np.float32)
    for dump in model.get_booster().get_dump(dump_format='json',with_stats=True):
        t={}
        flatten(json.loads(dump),t)
        trees.append([t[j] for j in range(len(t))])
        for i,row in enumerate(X):
            n=t[0]
            while len(n)>2: n=t[n[3] if row[n[1]]<n[2] else n[4]]
            predictions[i]+=np.float32(n[1])
    np.testing.assert_allclose(predictions,model.predict(X),atol=.005,rtol=0)
    return dict(p=params,trees=trees)

def build(custom=None):
    dates,X,y=sample()
    base=dict(DEFAULT_PARAMS,subsample=1.,colsample_bytree=1.)
    variants={'Calcul intégral':base,'Precap':DEFAULT_PARAMS}
    for k,v in zip(['n_estimators','max_depth','learning_rate','subsample','colsample_bytree','min_child_weight','reg_lambda'],[12,1,.3,.55,.5,8,30.]):
        variants[labels[k]]={**DEFAULT_PARAMS,k:v}
    if custom: variants['Mon essai']=custom
    data=dict(x=X.tolist(),y=y.tolist(),dates=dates.strftime('%a %d/%m').str[-5:].tolist(),
              models={k:train(p) for k,p in variants.items()})
    return Path(__file__).with_name('atelier.html').read_text(encoding='utf8').replace('/*PAYLOAD*/',json.dumps(data,ensure_ascii=False,separators=(',',':')))

def real(P):
    runs=[r for r in P['runs'] if r['model_id'] in P['models']]
    if not runs:
        st.info('Créez une prévision dans Prévisions pour suivre une journée du dossier.')
        return
    r=st.selectbox('Prévision',runs,index=len(runs)-1,format_func=lambda v:f"{v['start']} → {v['end']} · {v['id']}")
    b=P['models'][r['model_id']]
    dates=frame(r['predictions'])
    day=st.selectbox('Journée',dates.date.dt.strftime('%Y-%m-%d'))
    @st.cache_data(show_spinner=False,ttl=300,max_entries=6,scope='session')
    def compute(run_id,day,_b,_r):
        inputs=frame(_r['inputs'])
        vec=forecast(_b,inputs[inputs.date<=pd.Timestamp(day)],matrix=True).tail(1).drop(columns='date')
        booster=_b['model'].get_booster()
        raw=json.loads(booster.save_raw(raw_format='json'))
        details=raw['learner']
        start=float(str(details['learner_model_param']['base_score']).strip('[]'))
        trees=details['gradient_booster']['model']['trees']
        leaves=np.asarray(_b['model'].apply(vec.to_numpy())).reshape(-1).astype(int)
        corrections=[t['split_conditions'][i] for t,i in zip(trees,leaves)]
        curve=np.cumsum([start]+corrections,dtype=np.float32)
        return vec,curve,leaves
    vec,curve,leaves=compute(r['id'],day,b,r)
    expected=float(dates.loc[dates.date==pd.Timestamp(day),'pred'].iloc[0])
    if not np.isclose(curve[-1],expected,atol=.01,rtol=1e-6):
        st.error('La somme ne correspond pas à la prévision sauvegardée. Vérifiez la version du modèle.')
        return
    st.caption('Prévision reconstituée avec les entrées archivées, y compris les retards récursifs. Chaque feuille inclut déjà le pas de correction.')
    k=st.number_input('Arbre à détailler',1,len(leaves),1)
    import plotly.graph_objects as go
    fig=go.Figure(go.Scatter(y=curve,mode='lines',line_color='#087d74'))
    fig.add_scatter(x=[k],y=[curve[k]],mode='markers',marker_size=13,marker_color='#e89442')
    fig.update_layout(height=295,showlegend=False,xaxis_title='Arbres additionnés',yaxis_title='Prévision cumulée des arbres (€)',margin=dict(t=10,b=35))
    st.plotly_chart(fig,use_container_width=True)
    tree=json.loads(b['model'].get_booster()[k-1:k].get_dump(dump_format='json',with_stats=True)[0])
    tests=[]
    while 'leaf' not in tree:
        f=int(tree['split'][1:])
        v=np.float32(vec.iat[0,f])
        threshold=np.float32(tree['split_condition'])
        nxt=tree['missing'] if np.isnan(v) else tree['yes'] if v<threshold else tree['no']
        tests.append(dict(Variable=str(vec.columns[f]),Valeur=float(v),Seuil=float(threshold),
                          Décision='Manquante' if np.isnan(v) else '<' if v<threshold else '≥',Destination=nxt,Gain=tree['gain']))
        tree=next(c for c in tree['children'] if c['nodeid']==nxt)
    if tree['nodeid']!=leaves[k-1]: raise ValueError('Chemin non confirmé par XGBoost.')
    if tests: st.dataframe(pd.DataFrame(tests),hide_index=True)
    else: st.info('Cet arbre applique la même correction à toutes les journées.')
    st.write(f"Arbre {k} · {curve[k-1]:.4f} € {tree['leaf']:+.4f} € → {curve[k]:.4f} €")
    st.success(f"Après {len(leaves)} arbres · {curve[-1]:.2f} € · conforme à la prévision enregistrée.")
    st.json(b['params'],expanded=False)

def page(P):
    st.title('Atelier XGBoost')
    if st.radio('Support',['Commerce fictif','Mes prévisions'],horizontal=True)=='Mes prévisions':
        real(P)
        return
    with st.expander('Réentraîner le commerce fictif avec mes réglages'):
        st.caption('Essai indépendant du dossier. Les bornes limitent la taille de la démonstration.')
        with st.form('simulation'):
            cols=st.columns(2)
            bounds=dict(n_estimators=(1,500),max_depth=(1,8),learning_rate=(.001,1.),subsample=(.1,1.),colsample_bytree=(.1,1.),min_child_weight=(1,30),reg_lambda=(.001,100.))
            p={}
            for i,(k,v) in enumerate(DEFAULT_PARAMS.items()):
                lo,hi=bounds[k]
                p[k]=cols[i%2].number_input(labels[k],lo,hi,min(hi,max(lo,type(v)(P['params'].get(k,v)))),step=1 if isinstance(v,int) else .001,format='%d' if isinstance(v,int) else '%.3f')
            if st.form_submit_button('Entraîner et comparer'): st.session_state.lab_params=p
    cached=st.cache_data(show_spinner='Calcul des arbres…',max_entries=8)(build)
    st.iframe(cached(st.session_state.get('lab_params')),height='content')
if __name__=='__main__':
    Path('Precap-Atelier.html').write_text(build(),encoding='utf8')
