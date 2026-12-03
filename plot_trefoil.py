from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

ink = '#183247'
teal = '#116966'
muted = '#4d6170'
grid = '#cfdddd'
wash = '#f3f8f7'
paper = '#ffffff'
accent = '#a55229'
fig = plt.figure(figsize=(12,5.55),facecolor=paper)
fig.text(.048,.921,'Mapping a trefoil to the surface of a sphere',fontsize=23,weight='bold',color=ink)
fig.text(.048,.858,'Cast rays from the center. Where two strands meet the same ray, mark their radial order.',fontsize=12.3,color=muted)
fig.text(.049,.750,'Trefoil inside the ball',fontsize=15,weight='bold',color=ink)
fig.text(.410,.750,'Boundary sphere, opened along one meridian',fontsize=15,weight='bold',color=ink)
left=fig.add_axes([.044,.165,.30,.54])
left.axis('off')
left.set_aspect('equal')
left.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2))
left.add_patch(Circle((0,0),4,facecolor=wash,edgecolor='#a0b6b5',lw=1.1))
left.plot([0,4],[0,0],linestyle=(0,(3,3)),color=accent,lw=1.45)
left.plot([0],[0],'.',color=accent,ms=6)
left.text(-.06,-.24,'center',fontsize=8.5,color=accent,ha='center',va='top')
t=np.linspace(0,2*np.pi,3001)
def xy(t):
    a=2+np.cos(3*t)
    return a*np.cos(2*t), a*np.sin(2*t)
left.plot(*xy(t),color=teal,lw=3.2,solid_capstyle='round')
# Plan view, where the strand with greater z is on top.
for s in (np.pi/6,5*np.pi/6,3*np.pi/2):
    u=np.linspace(s-.065,s+.065,61)
    left.plot(*xy(u),lw=8.0,color=wash,solid_capstyle='butt')
    left.plot(*xy(u),lw=3.2,color=teal,solid_capstyle='round')
left.plot([1,3,4],[0,0,0],'o',color=accent,ms=4.4,zorder=5)
fig.text(.053,.104,'View from the north pole. The marked ray',fontsize=10.2,color=muted)
fig.text(.053,.065,'meets the knot at radii 1 and 3.',fontsize=10.2,color=muted)
ax=fig.add_axes([.465,.240,.493,.409],facecolor=wash)
def latitude(t):
    return np.rad2deg(np.arctan2(np.sin(3*t),2+np.cos(3*t)))
lon=np.linspace(-60,300,2401)
def lap(x,n):
    return latitude(np.deg2rad(x)/2+n*np.pi)
for n in (0,1):
    ax.plot(lon,lap(lon,n),color=teal,lw=3.0,zorder=3)
for i,xc in enumerate((0,120,240)):
    n=i%2
    x=np.linspace(xc-6,xc+6,91)
    ax.plot(x,lap(x,n),color=wash,lw=8.0,zorder=4,solid_capstyle='butt')
    ax.plot(x,lap(x,n),color=teal,lw=3.0,zorder=5,solid_capstyle='butt')
    u=np.deg2rad(xc)/2+n*np.pi
    assert np.isclose(np.linalg.norm([2+np.cos(3*u),np.sin(3*u)]),3)
    assert np.isclose(np.linalg.norm([2+np.cos(3*(u+np.pi)),np.sin(3*(u+np.pi))]),1)
ax.set(xlim=(-60,300),ylim=(-39,39))
xs=[-60,0,60,120,180,240,300]
ax.set_xticks(xs,[f'{x}°'.replace('-', '−') for x in xs])
ax.set_yticks([-30,0,30],['30° S','0°','30° N'])
ax.tick_params(colors=muted,labelsize=9.0,length=0,pad=5)
ax.grid(color=grid,lw=.8,ls=':')
for spine in ax.spines.values():
    spine.set_color('#b7cac9')
ax.set_xlabel('Longitude',size=10,color=muted,labelpad=4)
ax.set_ylabel('Latitude',size=10,color=muted,labelpad=5)
fig.text(.413,.104,'At each crossing the continuous stroke marks the outer strand.',fontsize=10.2,color=muted)
fig.text(.413,.065,'The two vertical edges of the map are the same meridian.',fontsize=10.2,color=muted)
out=Path.cwd()/'Trefoil_Boundary_Map.png'
fig.savefig(out,dpi=180,facecolor=paper)
with Image.open(out) as im:
    assert im.width==2160 and im.height==999
    im.verify()
print(out)
