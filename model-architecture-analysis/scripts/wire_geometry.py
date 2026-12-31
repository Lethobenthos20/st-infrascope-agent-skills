"""Orthogonal wire QA. A geometric crossing is not a logical junction."""
import math

EPS=1e-6

def same(a,b):
    return abs(a[0]-b[0])<EPS and abs(a[1]-b[1])<EPS

def hit(a,b,c,d):
    """Return point contact or positive-length collinear overlap."""
    av=abs(a[0]-b[0])<EPS;cv=abs(c[0]-d[0])<EPS
    if av==cv:
        fixed=0 if av else 1;axis=1-fixed
        if abs(a[fixed]-c[fixed])>EPS:return None
        lo=max(min(a[axis],b[axis]),min(c[axis],d[axis]))
        hi=min(max(a[axis],b[axis]),max(c[axis],d[axis]))
        if hi<lo-EPS:return None
        p=[0,0];p[fixed]=a[fixed];p[axis]=lo
        return ('overlap' if hi-lo>EPS else 'touch',tuple(p))
    if not av:return hit(c,d,a,b)
    x,y=a[0],c[1]
    if min(c[0],d[0])-EPS<=x<=max(c[0],d[0])+EPS and min(a[1],b[1])-EPS<=y<=max(a[1],b[1])+EPS:
        return ('touch',(x,y))
    return None

def crosses_rect(a,b,rect,pad=0):
    x,y,w,h=rect;x-=pad;y-=pad;w+=2*pad;h+=2*pad
    if abs(a[0]-b[0])<EPS:
        return x<a[0]<x+w and max(min(a[1],b[1]),y)<min(max(a[1],b[1]),y+h)
    return y<a[1]<y+h and max(min(a[0],b[0]),x)<min(max(a[0],b[0]),x+w)

def boundary_side(node,p):
    x,y,w,h=(node[k] for k in ('x','y','w','h'))
    sides=[]
    for side,condition in [('t',abs(p[1]-y)<EPS and x+EPS<p[0]<x+w-EPS),('b',abs(p[1]-y-h)<EPS and x+EPS<p[0]<x+w-EPS),('l',abs(p[0]-x)<EPS and y+EPS<p[1]<y+h-EPS),('r',abs(p[0]-x-w)<EPS and y+EPS<p[1]<y+h-EPS)]:
        if condition:sides.append(side)
    return sides[0] if len(sides)==1 else None

def rect_overlap(a,b,pad=0):
    x,y,w,h=a;u,v,s,t=b
    return max(x-pad,u)<min(x+w+pad,u+s) and max(y-pad,v)<min(y+h+pad,v+t)

def arrow_rect(edge):
    """Conservative bounds for renderer markerWidth/Height=7, refX=10.

    markerUnits defaults to strokeWidth; its tip lies on the target boundary.
    """
    a,b=edge['points'][-2:];size=7*(6 if edge['kind'] in ('read','write') else 3)
    if abs(a[0]-b[0])<EPS:
        return (b[0]-size/2,b[1]-size if b[1]>a[1] else b[1],size,size)
    return (b[0]-size if b[0]>a[0] else b[0],b[1]-size/2,size,size)

def audit(nodes,edges,junctions,width,height,labels=()):
    issues=[];segments=[]
    normals={'t':(0,-1),'b':(0,1),'l':(-1,0),'r':(1,0)}
    for i,e in enumerate(edges):
        name=e.get('id',f'e{i+1}');pts=e['points']
        def issue(code,detail):issues.append(dict(code=code,edge=name,detail=detail))
        if len(pts)<2:issue('empty_wire','wire needs at least two points');continue
        if not e.get('tensor'):issue('missing_tensor','wire must name the carried tensor or explicit tensor bundle')
        for point in pts:
            if len(point)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in point) or not (0<=point[0]<=width and 0<=point[1]<=height):
                issue('wire_bounds',str(point))
        for key,point,adj in [('source',pts[0],pts[1]),('target',pts[-1],pts[-2])]:
            obj=e[key]
            if obj in junctions:
                j=junctions[obj]
                if not same(point,(j['x'],j['y'])):issue('detached_endpoint',obj)
                if e.get('tensor')!=j['tensor']:issue('junction_tensor_mismatch',obj)
            elif obj in nodes:
                side=boundary_side(nodes[obj],point)
                if side is None:issue('detached_endpoint',obj);continue
                dx,dy=adj[0]-point[0],adj[1]-point[1];nx,ny=normals[side]
                if dx*nx+dy*ny<=0 or abs(dx*ny-dy*nx)>EPS:issue('wrong_port_direction',obj+' '+side)
            else:issue('unknown_endpoint',obj)
        for si,(a,b) in enumerate(zip(pts,pts[1:])):
            if same(a,b):issue('zero_segment',str(si));continue
            if abs(a[0]-b[0])>EPS and abs(a[1]-b[1])>EPS:issue('diagonal',str(si));continue
            segments.append((i,si,a,b))
            for nid,n in nodes.items():
                rect=tuple(n[k] for k in ('x','y','w','h'))
                if crosses_rect(a,b,rect):issue('wire_through_node',nid)
            for li,rect in labels:
                if crosses_rect(a,b,rect,4):issue('wire_through_label',str(li))
    # Centerlines alone miss overlapping arrowheads at neighboring input ports.
    arrows=[]
    for i,e in enumerate(edges):
        if e['target'] in junctions or len(e['points'])<2:continue
        rect=arrow_rect(e);arrows.append((i,rect))
        a,b=e['points'][-2:];size=rect[2]
        if abs(a[0]-b[0])+abs(a[1]-b[1])<size:
            issues.append(dict(code='short_arrow_approach',edge=e.get('id',str(i))))
        for nid,n in nodes.items():
            if rect_overlap(rect,tuple(n[k] for k in ('x','y','w','h'))):
                issues.append(dict(code='arrow_through_node',edge=e.get('id',str(i)),detail=nid))
        for li,label in labels:
            if rect_overlap(rect,label,4):issues.append(dict(code='arrow_through_label',edge=e.get('id',str(i)),detail=str(li)))
        for k,si,c,d in segments:
            if k!=i and crosses_rect(c,d,rect,2):
                issues.append(dict(code='arrow_through_wire',edge=e.get('id',str(i)),other=edges[k].get('id',str(k))))
    for ai,(i,a) in enumerate(arrows):
        for k,b in arrows[ai+1:]:
            if rect_overlap(a,b,2):issues.append(dict(code='arrow_overlap',edge=edges[i].get('id',str(i)),other=edges[k].get('id',str(k))))
    contacts=set()
    for ix,(i,si,a,b) in enumerate(segments):
        for k,sj,c,d in segments[ix+1:]:
            if i==k and abs(si-sj)<=1:continue
            contact=hit(a,b,c,d)
            if not contact:continue
            typ,p=contact;e,f=edges[i],edges[k]
            if i!=k and typ=='touch':
                # Only a declared shared endpoint permits touching. Interior contacts
                # and two incoming tensors sharing an operator port are ambiguous.
                allowed=False
                for ek,ep in [('source',e['points'][0]),('target',e['points'][-1])]:
                    for fk,fp in [('source',f['points'][0]),('target',f['points'][-1])]:
                        if e[ek]==f[fk] and same(p,ep) and same(p,fp):
                            if e[ek] in junctions and e.get('tensor')==f.get('tensor'):allowed=True
                            elif ek==fk=='source' and e.get('tensor')==f.get('tensor'):allowed=True
                if allowed:continue
            key=(i,k,typ,p)
            if key not in contacts:
                contacts.add(key);issues.append(dict(code='wire_overlap' if typ=='overlap' else 'undeclared_contact',edge=e.get('id',str(i)),other=f.get('id',str(k)),point=p))
    return dict(status='fail' if issues else 'pass',issues=issues,edges=len(edges),junctions=len(junctions),scope='geometry and declared tensor junctions; not a proof of model semantics')
