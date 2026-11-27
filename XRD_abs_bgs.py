"""
Created 27. November 2026 by Daniel Van Opdenbosch, Technical University of Munich

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed without any warranty or implied warranty of merchantability or fitness for a particular purpose. See the GNU general public license for more details: <http://www.gnu.org/licenses/>
"""

import os
import ray
import glob
import numpy as np
import lmfit as lm
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy import signal
from scipy.special import iv as B
from scipy.special import modstruve as S

def AL(z):
    return 2*(B(0,z)-S(0,z)-np.where(z!=0,(B(1,z)-S(1,z))/z,0))

def AB(z):
    return np.where(z!=0,(B(1,2*z)-S(1,2*z))/z,0)

def Acap(mu,r,tt_deg):
    z=2*mu*r
    theta=np.radians(tt_deg/2)
    return AL(z)*np.cos(theta)**2+AB(z)*np.sin(theta)**2

def Aflat(mu,t,tt_deg):
    theta=np.radians(tt_deg/2)
    return np.exp(-mu*t/np.cos(theta))

def Aref(mu,t,tt_deg):
    return 1-np.exp(-mu*t*(2/np.sin(np.radians(tt_deg/2))))

abscorr=input('Korrektur fuer Absorption [True / False]? ')
if abscorr=='' or 'rue' in abscorr:
    abscorr=True
    geom=input('Geometrie [Reflektion / Transmission / Kapillare]: ')
    d=eval(input('Probendicke / m: '))
else:
    abscorr=eval(abscorr)
    geom=''
Mleer=input('Haltermessung: ')

tt,yh0=np.genfromtxt((l.replace('*','#') for l in open(Mleer)),unpack=True,usecols=(0,1))
inter=interpolate.interp1d(tt,yh0)

os.system('mv mu.log mu.alt')

@ray.remote
def corr(f):
    fn=os.path.splitext(f)[0]

    tt_deg,yobs=np.genfromtxt((l.replace('*','#') for l in open(f)),unpack=True,usecols=(0,1))
    step=np.gradient(tt_deg)[0]

    args=(tt_deg>=min(tt))&(tt_deg<=max(tt))
    tt_deg,yobs=tt_deg[args],yobs[args]
    yh=signal.savgol_filter(inter(tt_deg),int(0.5/step)+1,1)

    peaks,properties=signal.find_peaks(yh,prominence=100,width=(int(0.5/step),int(1/step)))
    argscut=[np.arange(p-2*int(properties['widths'][i]),p+2*int(properties['widths'][i])) for i,p in enumerate(peaks)]

    if len(peaks)>1:
        relints=[np.trapz(yobs[a]-min(yobs[a]),x=tt_deg[a])/np.trapz(yh[a]-min(yh[a]),x=tt_deg[a]) for a in argscut]
        argscut=np.concatenate(argscut)

        params=lm.Parameters()
        params.add('mu',0,vary=abscorr)
        params.add('t',d,vary=False)
        def residual(params):
            prm=params.valuesdict()
            return np.quantile(relints-(1-Aref(prm['mu'],prm['t'],tt_deg[peaks])),0)
        results=lm.minimize(residual,params)
        prm=results.params.valuesdict()

        # ~ plt.close('all')
        # ~ plt.plot(tt_deg[peaks],relints)
        # ~ plt.plot(tt_deg,1-Aref(prm['mu'],prm['t'],tt_deg))
        # ~ plt.show()

        Cyh=1-Aref(prm['mu'],prm['t'],180)
        yobs/=Aref(prm['mu'],prm['t'],tt_deg)
    elif 'rans' in geom:
        argscut=[]
        zle,yzle=np.genfromtxt((l.replace('*','#') for l in open(Mleer)),unpack=True,usecols=(0,1))
        zme,yzme=np.genfromtxt((l.replace('*','#') for l in open(f)),unpack=True,usecols=(0,1))

        params=lm.Parameters()
        params.add('mu',0,vary=abscorr)
        params.add('t',d,vary=False)

        def residual(params):
            prm=params.valuesdict()
            A=Aflat(prm['mu'],prm['t'],zme)
            A0=Aflat(prm['mu'],prm['t'],0)
            res=(yzme/A-A0*yzle)*np.sin(np.radians(zme))**2
            tail=res[-100:]
            return tail/tail.mean()-1
        results=lm.minimize(residual,params)
        prm=results.params.valuesdict()

        Cyh=Aflat(prm['mu'],prm['t'],0)
        yobs/=Aflat(prm['mu'],prm['t'],tt_deg)
    elif 'apil' in geom:
        argscut=[]
        zle,yzle=np.genfromtxt((l.replace('*','#') for l in open(Mleer)),unpack=True,usecols=(0,1))
        zme,yzme=np.genfromtxt((l.replace('*','#') for l in open(f)),unpack=True,usecols=(0,1))

        params=lm.Parameters()
        params.add('mu',0,vary=abscorr)
        params.add('t',d,vary=False)

        def residual(params):
            prm=params.valuesdict()
            A=Acap(prm['mu'],prm['t']/2,zme)
            A0=Acap(prm['mu'],prm['t']/2,0)
            res=(yzme/A-A0*yzle)*np.sin(np.radians(zme))**2
            tail=res[-100:]
            return tail/tail.mean()-1
        results=lm.minimize(residual,params)
        prm=results.params.valuesdict()

        Cyh=Acap(prm['mu'],prm['t']/2,0)
        yobs/=Acap(prm['mu'],prm['t']/2,tt_deg)                                 #abs
    else:
        argscut=[]
        Cyh=(min(yobs[:10])-max(yobs[-10:]))/(min(yh[:10])-max(yh[-10:]))

    yobs-=Cyh*yh                                                                #bgs

    tt_deg_c,yobs_c=np.delete(tt_deg,argscut),np.delete(yobs,argscut)

    # ~ Cyh=(max(yobs[argscut])-min(yobs[argscut]))/(max(yh[argscut])-min(yh[argscut]))/2

    plt.close('all')
    plt.plot(tt_deg,yobs+Cyh*yh)
    plt.plot(tt_deg,Cyh*yh)
    plt.plot(tt_deg[peaks],Cyh*yh[peaks],'+')
    plt.plot(tt_deg_c,yobs_c)
    if len(peaks)>1:
        plt.figtext(0.15,0.15,'scale=%.3f'%Cyh+'\n mu=%.2f'%prm['mu']+'/m')
        print(fn,prm['mu'],file=open('mu.log','a'))
    else:
        plt.figtext(0.15,0.15,'scale=%.3f'%Cyh)

    # ~ plt.yscale('log')

    plt.xlabel('2theta/deg')
    plt.ylabel('I/1')
    plt.savefig(fn+'_abs_bgs.png')
    plt.savefig(fn+'_abs_bgs.pdf')

    np.savetxt(fn+'_abs_bgs.xy',np.transpose([tt_deg_c,abs(yobs_c)]),fmt='%.6f')

ray.get([corr.remote(f) for ext in ('*.xy','*.ras') for f in glob.glob(ext) if 'bgs' not in f.lower()])
