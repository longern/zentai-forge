struct View {
  right: vec4f,
  up: vec4f,
  toward: vec4f,
  origin: vec4f,
  line: vec4f,
  palette: array<vec4f, 16>,
}
struct Node { p: vec4f, n: vec4f }
struct Outputs {
 @builtin(position) screen: vec4f,
 @location(0) normal: vec3f,
 @location(1) color: vec3f,
 @location(2) bary: vec3f,
 @location(3) @interpolate(flat) edge: u32
}
@group(0) @binding(0) var<uniform> v:View;
@group(0) @binding(1) var<storage, read> vertex:array<Node>;
@group(0) @binding(2) var<storage, read> cells:array<vec4u>;
@vertex fn vs(@builtin(vertex_index) i:u32) -> Outputs {
 let tri=cells[i/3u];
 let node=vertex[tri[i%3u]];
 let offset=node.p.xyz-v.origin.xyz;
 var o: Outputs;
 o.screen=vec4f(dot(offset,v.right.xyz)*v.right.w,dot(offset,v.up.xyz)*v.up.w,.5-dot(offset,v.toward.xyz)/v.toward.w,1.);
 o.normal=vec3f(dot(node.n.xyz,v.right.xyz),dot(node.n.xyz,v.up.xyz),dot(node.n.xyz,v.toward.xyz));
 let id=tri.w & 255u;
 o.color=v.palette[id].xyz;
 o.color=mix(o.color,vec3f(.82,.87,.94),select(0.,.38,u32(v.line.y)!=id));
 o.bary=vec3f(0.);
 o.bary[i%3u]=1.;
 o.edge=tri.w>>8u;
 return o;
}
@fragment fn fs(in:Outputs)->@location(0) vec4f{
 let n=normalize(in.normal);
 let key=normalize(vec3f(-.53,.73,.66));
 let light=.57+.54*clamp(.38+.68*dot(n,key),0.,1.);
 let rim=.18*pow(1.-min(abs(n.z),1.),2.25);
 let spec=.13*pow(max(0.,dot(normalize(key+vec3f(0.,0.,1.)),n)),26.);
 let halo=.18*pow(max(0.,dot(normalize(vec3f(.7,.3,-.4)),n)),3.);
 let color=in.color*light+vec3f(rim+spec+halo)+vec3f(.018,.024,.05);
 let dx=dpdx(in.bary);
 let dy=dpdy(in.bary);
 let d=abs(in.bary)/max(sqrt(dx*dx+dy*dy),vec3f(1e-7));
 let ids=(vec3u(in.edge)>>vec3u(0u,7u,14u))&vec3u(127u);
 let mask=ids!=vec3u(0u);
 let weights=select(vec3f(1e5),d,mask);
 let gap=min(weights.x,min(weights.y,weights.z));
 let line=1.-smoothstep(max(0.,v.line.x-.6),v.line.x+.6,gap);
 let focus=select(vec3f(1e5),d,ids==vec3u(u32(v.line.z)));
 let hot=min(focus.x,min(focus.y,focus.z));
 let accent=select(0.,1.-smoothstep(v.line.x*2.1,v.line.x*3.0,hot),v.line.z>0.);
 return vec4f(mix(mix(color,vec3f(.99),line*.93),vec3f(1.,.42,.05),accent),1.);
}
