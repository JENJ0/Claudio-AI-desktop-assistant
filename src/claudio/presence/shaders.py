"""The programs of the graphics card that draw the brain (GLSL 1.20), from preview v10.

What they receive (`Brain.draw`): T time, E glow, L listening, K thinking, V voice, S size,
B light (0 = grey), N wave of the last change, P way of the lights along the wires, F way of
the streams, H the last words said, W and G age and strength of the last changes of state,
c1 c2 c3 the colours, rot how the brain is turned, asp the shape of the screen."""

_VERSION = "#version 120\n"

_BODY = (
    _VERSION
    + """
uniform float T, E, L, K, V, S, B, N;
uniform vec2 rot, asp;
uniform vec4 H[6];

vec3 spin(vec3 p) {
  float a = cos(rot.x), b = sin(rot.x), c = cos(rot.y), d = sin(rot.y);
  p = vec3(a * p.x + b * p.z, p.y, a * p.z - b * p.x);
  return vec3(p.x, c * p.y - d * p.z, d * p.y + c * p.z);
}

float own(vec3 p) { return fract(sin(dot(p, vec3(41.3, 289.1, 97.7))) * 43758.5); }

/* how far this point is pushed out: by the last words, and now and then by itself */
float push(vec3 p) {
  float r = own(p), k = 0.;
  float tip = mix(.8, .2 + 2.1 * pow(r, 4.), smoothstep(.5, .62, length(p)));
  vec3 d = normalize(p + 1e-4);
  for (int i = 0; i < 6; i++)
    k += smoothstep(.52, .95, dot(d, H[i].xyz) + (r - .5) * .1) * H[i].w * tip;
  k += (L * .45 + K * .6 + .12) * pow(max(0., sin(T * (.7 + r * 1.6) + r * 60.)), 10.)
    * step(.72, fract(r * 7.));
  return min(k, 2.2);
}

vec3 swell(vec3 p) {
  p += normalize(p + 1e-4) * push(p) * .17;
  return p * S * (1. + V * .03 * sin(T * 2.4 + p.z * 3.) + L * .015 * sin(T * 5. + p.y * 8.));
}

vec4 flat4(vec3 q) {
  float z = 3.4 - q.z;
  return vec4(q.x * 2.05 / z * asp.x, (q.y * 2.05 / z - .045) * asp.y, 0., 1.);
}

float lit(vec3 p) { return smoothstep(-.1, .1, B * 2.8 - 1.4 - p.z); }

float beat(vec3 p, float seed) {
  vec3 g = floor(p * 9.) / 9.;
  return pow(max(0., sin(dot(g, vec3(.25, .45, 1.)) * 5. - T * 5.)), 5.) * L
    + pow(max(0., sin(atan(g.y, g.z) * 2. + T * 4.)), 7.) * K * 1.1
    + max(0., V * (.1 + .08 * sin(seed * 6.3 + T * 2.4)))
    + step(.985, sin(T * (.6 + seed) + seed * 90.)) * .7 + push(p) * .65 + N;
}
"""
)

DOT_VERTEX = (
    _BODY
    + """
attribute vec3 p, n;
attribute float seed, size;
uniform float px;
varying float a, b, on, sq;

void main() {
  vec3 q = spin(swell(p)), m = spin(n);
  gl_Position = flat4(q);
  on = lit(p);
  b = beat(p, seed) * on;
  a = mix(.05, 1., smoothstep(-.1, .75, m.z)) * (.28 + .72 * E);
  sq = step(size, 0.);
  gl_PointSize = px * abs(size) * (1. + b * .55) / (3.4 - q.z);
}
"""
)

DOT_FRAGMENT = (
    _VERSION
    + """
uniform vec3 c1, c2, c3;
uniform float E;
varying float a, b, on, sq;

void main() {
  vec2 v = abs(gl_PointCoord - .5);
  float r = length(v), side = max(v.x, v.y);
  float square = step(side, .36) * (.55 + .45 * step(side, .24));
  float disc = smoothstep(.24, .14, r) + smoothstep(.5, .1, r) * .35;
  vec3 c = mix(mix(c1, c2, .35 + .5 * E), c3, clamp(b, 0., 1.) * .85);
  c = mix(vec3(.22, .253, .297), c, on);
  gl_FragColor = vec4(c * a * (sq > .5 ? square : disc) * (.6 + b * .8), 1.);
}
"""
)

WIRE_VERTEX = (
    _BODY
    + """
attribute vec3 p, p2, n;
attribute float seed, t, side, end;
uniform float wide;
varying float a, h, sd, on, b;

void main() {
  vec4 A = flat4(spin(swell(p))), C = flat4(spin(swell(p2)));
  vec2 d = (C.xy - A.xy) / asp;
  d /= max(length(d), 1e-5);
  vec3 me = end > .5 ? p2 : p;
  gl_Position = end > .5 ? C : A;
  gl_Position.xy += vec2(-d.y, d.x) * side * wide * asp;
  on = lit(me);
  b = beat(me, seed) * on;
  h = t;
  sd = seed;
  a = mix(.04, 1., smoothstep(-.1, .75, spin(n).z));
}
"""
)

WIRE_FRAGMENT = (
    _VERSION
    + """
uniform vec3 c1, c2, c3;
uniform float P, E;
varying float a, h, sd, on, b;

void main() {
  float s = fract(P * (.6 + sd) + sd * 7.) * 1.3 - .15;
  float go = smoothstep(.17, 0., abs(h - s)) * on;
  vec3 c = mix(mix(c1, c2, .2 + .45 * E), c3, clamp(go + b * .4, 0., 1.) * .85);
  c = mix(vec3(.143, .165, .198), c, on);
  gl_FragColor = vec4(c * a * ((.13 + .3 * E) + go * E * 1.1 + b * .4), 1.);
}
"""
)

BACK_VERTEX = (
    _VERSION
    + """
attribute vec2 p;
varying vec2 u;

void main() {
  u = p;
  gl_Position = vec4(p, 0., 1.);
}
"""
)

BACK_FRAGMENT = (
    _VERSION
    + """
uniform vec2 asp;
uniform float T, E, V, B, F;
uniform vec3 c1, c2;
uniform vec4 W, G;
varying vec2 u;

float h(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5); }

/* the waves of the last changes of state, at this distance from the brain */
float wave(float r) {
  float s = 0.;
  for (int i = 0; i < 4; i++) {
    float f = r - .3 - W[i] * 1.25;
    s += (exp(-f * f * 260.) + .35 * exp(-f * f * 26.)) * exp(-W[i] * 1.3) * G[i];
  }
  return s;
}

/* the streams of data: 150 rays, each with its own speed and gaps, fading near the brain */
void main() {
  vec2 o = u / asp - vec2(0., -.04);
  float r = length(o), w = wave(r), clear = smoothstep(.42, .85, r), live = .35 + .65 * E;
  vec3 c = c1 * exp(-r * r * 2.4) * (.2 + .1 * V) * E, hi = mix(c1, c2, .55);
  float a = atan(o.y, o.x) / 6.2832 * 150., k = h(vec2(floor(a), 3.));
  float flow = log(r + .02) * 1.5 - F * (.05 + .11 * k) + k * 13., s = fract(flow);
  float on = step(.42, h(vec2(floor(a), floor(flow))));
  float x = abs(fract(a) - .5) * r * .042, thin = smoothstep(.0021 + .0012 * r, 0., x);
  float tail = pow(s, 5.) * step(s, .985);
  float head = smoothstep(.93, .97, s) * step(s, .985);
  c += (c1 * thin * (.09 + tail * 1.1) + hi * thin * head * .9) * on * clear * live
    * (1. + .8 * V);
  c += hi * w * (.1 + thin * on * 1.2);
  float lit = smoothstep(-.35, .35, B * 2.8 - r - .35);
  c = mix(vec3(.86, 1., 1.17) * dot(c, vec3(.25, .45, .4)) * 1.1, c, lit);
  gl_FragColor = vec4(c + (h(u * 91. + T) - .5) / 255., 1.);
}
"""
)
