#!/usr/bin/env python3
"""Generation 2: a dressed customs pavilion, metres, Z up."""
from __future__ import annotations
import sys
import math
from pathlib import Path
_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_procgen_recipes

PROCGEN_RECIPES = resolve_procgen_recipes()
if str(PROCGEN_RECIPES) not in sys.path: sys.path.insert(0, str(PROCGEN_RECIPES))
from kitlib import Kit, Graph, C, control, port
OUT_ROOT = Path(__file__).resolve().parent / 'workspace'
BUTT = 0.0005

def build_pavilion(kit: Kit) -> None:
    g = Graph()
    controls = {'width': control(6.0,4.8,7.6), 'depth': control(4.6,3.8,5.8), 'height': control(4.2,3.6,5.2)}
    W,D,H = C('width'),C('depth'),C('height')
    W2=g.let('W2',W*0.5); D2=g.let('D2',D*0.5)
    ph=0.45; wt=0.34; ch=0.24; parh=0.36
    bh=g.let('body_h',H-ph-ch); zb=g.let('z_body',ph+BUTT)
    zc=g.let('z_cornice',ph+bh+2*BUTT); zp=g.let('z_parapet',zc+ch+BUTT)
    inner_d=g.let('inner_d',D-2*wt-2*BUTT)
    wx=g.let('window_x',W2-1.0); wz=g.let('window_base',zb+0.72)
    parts=[]
    def boxmat(name, size, at, slot):
        g.box(name+'-raw',size,at); g.mat(name,name+'-raw',slot); parts.append(name)
    boxmat('plinth',[W+0.24,D+0.24,ph],[0,0,ph/2],'limestone')
    # Faint tooling on the plinth face, projected to its finished mesh.
    parts.remove('plinth')
    g.guide('plinth-groove-guide',[-W2+0.18,-D2-0.121,0.34],[W2-0.18,-D2-0.121,0.34])
    g.seam('plinth-groove','plinth','plinth-groove-guide',width=0.008,depth=0.003,reach=0.04); parts.append('plinth-groove')
    # Four masonry leaves with surface-level ashlar, not geometry joints.
    for tag, size, at, rot, cs in [
        ('front',[W,wt,bh],[0,-D2+wt/2,zb+bh/2],[math.pi/2,0,0],[W-0.6,bh-0.1]),
        ('rear',[W,wt,bh],[0,D2-wt/2,zb+bh/2],[math.pi/2,0,0],[W-0.6,bh-0.1]),
        ('west',[wt,inner_d,bh],[-W2+wt/2,0,zb+bh/2],[math.pi/2,0,math.pi/2],[D-0.7,bh-0.1]),
        ('east',[wt,inner_d,bh],[W2-wt/2,0,zb+bh/2],[math.pi/2,0,math.pi/2],[D-0.7,bh-0.1])]:
        g.box(tag+'-wall-raw',size,at); g.mat(tag+'-wall-mat',tag+'-wall-raw','chipped-limestone')
        loc={'front':[0,-D2-0.02,zb+bh/2], 'rear':[0,D2+0.02,zb+bh/2], 'west':[-W2-0.02,0,zb+bh/2], 'east':[W2+0.02,0,zb+bh/2]}[tag]
        g.courses(tag+'-courses',at=loc,r=rot,size=cs,course=0.38,block=0.76)
        g.seam(tag+'-wall',tag+'-wall-mat',tag+'-courses',width=0.012,depth=0.005,reach=0.25); parts.append(tag+'-wall')
    g.corner_quoins('quoins',W,D,z_base=zb,height=bh,long_len=0.28,short_len=0.19,proud=0.038,slot='limestone',gap=BUTT); parts.append('quoins')
    for tag,sx in [('L',-1),('R',1)]:
        x=sx*wx
        g.window_surround('front-sur-'+tag,0.78,1.48,at=[x,-D2,wz],jamb_w=0.10,slot='limestone'); parts.append('front-sur-'+tag)
        g.sash_window('front-sash-'+tag,0.779,1.479,wall_depth=0.07,mullions=2,transoms=2,sill_h=0,lintel_h=0,frame_slot='sash-'+tag,at=[x,-D2,wz+0.1615]); parts.append('front-sash-'+tag)
    for tag,sx,face in [('W',-1,'-x'),('E',1,'+x')]:
        g.window_surround('side-sur-'+tag,0.94,1.48,at=[sx*W2,0,wz],jamb_w=0.11,slot='limestone',facing=face); parts.append('side-sur-'+tag)
        g.sash_window('side-sash-'+tag,0.939,1.479,wall_depth=0.07,mullions=2,transoms=2,sill_h=0,lintel_h=0,frame_slot='side-sash-'+tag,facing=face,at=[sx*W2,0,wz+0.1615]); parts.append('side-sash-'+tag)
    g.panelled_door('front-door',width=1.36,height=2.35,at=[0,-D2,zb],glazed_upper=False,panels_x=2,door_slot='timber',frame_slot='painted-iron',stone_slot='limestone'); parts.append('front-door')
    boxmat('rear-door',[1.08,0.07,2.18],[0,D2+0.035+BUTT,zb+1.09],'timber')
    boxmat('entry-step',[1.90,0.46,ph*0.5],[0,-D2-0.12-0.23-BUTT,ph*0.25],'limestone')
    # Layered entablature, perimeter parapet and slate deck.
    boxmat('cornice',[W+0.28,D+0.28,ch],[0,0,zc+ch/2],'limestone')
    for tag,sy in [('f',-1),('b',1)]:
        boxmat('cornice-mould-'+tag,[W+0.28,0.035,0.055],[0,sy*(D2+0.14+BUTT+0.0175),zc+0.17],'limestone')
    for tag,sx in [('l',-1),('r',1)]:
        boxmat('cornice-mould-'+tag,[0.035,D+0.28,0.055],[sx*(W2+0.14+BUTT+0.0175),0,zc+0.17],'limestone')
    pt=0.24
    boxmat('par-f',[W+0.1,pt,parh],[0,-(D2+0.05-pt/2),zp+parh/2],'limestone')
    boxmat('par-b',[W+0.1,pt,parh],[0,D2+0.05-pt/2,zp+parh/2],'limestone')
    psd=g.let('par_side_depth',D+0.10-2*pt-2*BUTT)
    for tag,sx in [('l',-1),('r',1)]: boxmat('par-'+tag,[pt,psd,parh],[sx*(W2+0.05-pt/2),0,zp+parh/2],'limestone')
    boxmat('roof-deck',[W-0.42,D-0.42,0.12],[0,0,zp+0.06],'slate')
    g.louvred_lantern('roof-vent',0.72,0.62,0.52,z_base=zp+0.12+BUTT,louvres=4,frame_slot='copper',roof_slot='slate',trim_slot='copper'); parts.append('roof-vent')
    # Dressed chamfered and weighted-normal dentils.
    for side,sy in [('f',-1),('b',1)]:
        for i in range(13):
            nm='dentil-'+side+str(i); x=(W-0.9)*(i/12-0.5)
            g.box(nm+'-b',[0.13,0.13,0.17],[x,sy*(D2+BUTT+0.065),zc-0.085-BUTT])
            g.chamfer(nm+'-c',nm+'-b',width=0.012,segments=2,profile=0.5,clampOverlap=1)
            g.smooth(nm+'-s',nm+'-c',angle=55,weighting='areaSq'); g.mat(nm,nm+'-s','limestone'); parts.append(nm)
    # Individually closed striped sloping canvas wedges with hanging valance.
    awz=g.let('awning_z',zb+2.54)
    n=10; aw=1.78; pitch=aw/n
    for i in range(n):
        x0=-aw/2+i*pitch+BUTT; x1=-aw/2+(i+1)*pitch-BUTT
        y0=-D2-BUTT; y1=-D2-0.90; za=awz; ze=awz-0.24; th=0.045
        vs=[[x0,y0,za],[x1,y0,za],[x1,y1,ze],[x0,y1,ze],[x0,y0,za-th],[x1,y0,za-th],[x1,y1,ze-th],[x0,y1,ze-th]]
        fs=[[3,2,1,0],[4,5,6,7],[5,4,0,1],[6,5,1,2],[7,6,2,3],[4,7,3,0]]
        nm='awning-stripe-'+str(i); g.n(nm+'-b','surface',vertices=vs,faces=fs); g.mat(nm,nm+'-b','canvas' if i%2==0 else 'slate'); parts.append(nm)
        boxmat('valance-'+str(i),[pitch-2*BUTT,0.025,0.10],[(x0+x1)/2,y1-0.0125-BUTT,ze-0.06],'canvas' if i%2==0 else 'slate')
    # Bracket plates receive SDF bolt rows after their mesh has been built.
    for tag,sx in [('l',-1),('r',1)]:
        x=sx*0.83
        boxmat('bracket-plate-'+tag,[0.045,0.035,0.44],[x,-D2-0.0175-BUTT,awz-0.34],'painted-iron')
        parts.remove('bracket-plate-'+tag)
        g.guide('bracket-bolts-guide-'+tag,[x,-D2-0.036,awz-0.53],[x,-D2-0.036,awz-0.15])
        g.rivets('bracket-bolts-'+tag,'bracket-plate-'+tag,'bracket-bolts-guide-'+tag,pitch=0.095,radius=0.006,height=0.004,reach=0.04); parts.append('bracket-bolts-'+tag)
        g.rod('bracket-rail-'+tag+'-raw',[x,-D2-0.0565,awz-0.48],[x,-D2-0.85,awz-0.302],0.015,sides=8,cap='ngon')
        g.mat('bracket-rail-'+tag,'bracket-rail-'+tag+'-raw','painted-iron'); parts.append('bracket-rail-'+tag)
        arc=[]
        for k in range(25):
            a=1.65*math.pi*k/24
            arc.append([x,-D2-(0.15-0.097*math.cos(a)),awz-0.23+0.097*math.sin(a)])
        g.n('bracket-scroll-'+tag+'-raw','sweep',path=arc,radius=0.012,sides=8,cap='ngon')
        g.mat('bracket-scroll-'+tag,'bracket-scroll-'+tag+'-raw','painted-iron'); parts.append('bracket-scroll-'+tag)
    boxmat('plaque',[1.32,0.045,0.28],[0,-D2-0.0225-BUTT,awz+0.22],'bronze'); parts.remove('plaque')
    g.text('plaque-text','plaque',at=[0,-D2-0.048,awz+0.22],text='OCTROI',size=0.16,direction=[1,0,0],align='centre',profile='bead',height=0.006,slot='ivory',reach=0.25)
    g.guide('plaque-rivet-guide',[-0.60,-D2-0.048,awz+0.12],[0.60,-D2-0.048,awz+0.12])
    g.rivets('plaque-detail','plaque-text','plaque-rivet-guide',pitch=0.12,radius=0.008,height=0.005,reach=0.25)
    g.guide('plaque-top-guide',[-0.60,-D2-0.048,awz+0.32],[0.60,-D2-0.048,awz+0.32])
    g.rivets('plaque-top-detail','plaque-detail','plaque-top-guide',pitch=0.12,radius=0.008,height=0.005,reach=0.25); parts.append('plaque-top-detail')
    # Chaikin limit-surface glass lanterns on iron backplates.
    for tag,sx in [('l',-1),('r',1)]:
        x=sx*0.75
        boxmat('sconce-mount-'+tag,[0.07,0.04,0.30],[x,-D2-0.02-BUTT,zb+2.10],'painted-iron')
        g.n('globe-raw-'+tag,'cylinder',radius=0.075,height=0.20,sides=12,cap='quad')
        g.crease('globe-crease-'+tag,'globe-raw-'+tag,sharpness=2.4,min_angle=35)
        g.subdivide('globe-sds-'+tag,'globe-crease-'+tag,levels=2,creaseMethod='chaikin',limit=1,limit_normals=1,lodLevels=[2,1,0])
        g.xf('globe-pos-'+tag,'globe-sds-'+tag,t=[x,-D2-0.04-0.075-2*BUTT,zb+2.10])
        g.mat('globe-'+tag,'globe-pos-'+tag,'glass'); parts.append('globe-'+tag)
    g.join('pavilion',*parts)
    ports={'base':port([0,0,0],[0,0,-1],'footing'),'front':port([0,-D2,0],[0,-1,0],'facade')}
    kit.module('customs-pavilion',controls,g,'pavilion',ports)

def main():
    kit=Kit(OUT_ROOT,'recipes/site/coevolution','site-coevolution'); build_pavilion(kit); kit.close()
    print('Built customs-pavilion (Gen 2)')
if __name__=='__main__': main()
