/* Methods to compute pixel overlap areas on the sphere.
 *
 * Originally developed in 2003 / 2004 by John Good.
 */

#include <stdio.h>
#if defined(_MSC_VER)
  #define _USE_MATH_DEFINES
#endif
#include <math.h>
#include "mNaN.h"
#include "overlapArea.h"

// Constants

#if defined(DEBUG_OVERLAP_AREA)
    const int DEBUG = 10;
#else
    const int DEBUG = 0;
#endif

const double DEG_TO_RADIANS = M_PI / 180.;
const int NP = 4;
const int NQ = 4;

// Distance in radians (2e-7 arcsec) below which a corner lies on an edge.
// This is above the rounding of the corner coordinates, so that pixels that
// share an edge do not overlap.
const double ON_EDGE = 1e-12;

typedef struct vec {
  double x;
  double y;
  double z;
} Vec;

// Function prototypes

int Cross(Vec *a, Vec *b, Vec *c);
double Dot(Vec *a, Vec *b);
double Normalize(Vec *a);

void ComputeIntersection(Vec *P, Vec *Q, Vec *V, int *nv);
void EnsureCounterClockWise(Vec *V);

double PolygonArea(int nv, Vec *V);

/*
 * 2D polygon helpers for the planar approximation path.
 */

static double cross2d(double ax, double ay, double bx, double by) {
  return ax * by - ay * bx;
}

static double polyArea2D(const double *x, const double *y, int n) {
  int i, j;
  double area = 0;
  for (i = 0; i < n; ++i) {
    j = (i + 1) % n;
    area += x[i] * y[j] - x[j] * y[i];
  }
  return fabs(area) / 2.0;
}

static void ensureCCW2D(double *x, double *y, int n) {
  int i, j;
  double area = 0;
  double tmp;
  for (i = 0; i < n; ++i) {
    j = (i + 1) % n;
    area += x[i] * y[j] - x[j] * y[i];
  }
  if (area < 0) {
    for (i = 0; i < n / 2; ++i) {
      j = n - 1 - i;
      tmp = x[i]; x[i] = x[j]; x[j] = tmp;
      tmp = y[i]; y[i] = y[j]; y[j] = tmp;
    }
  }
}

/*
 * Build an orthonormal tangent plane basis at a point on the unit sphere,
 * then project vertices onto that plane.
 *
 * center: unit vector defining the tangent point
 * V:      array of nv unit vectors to project
 * nv:     number of vertices
 * px, py: output arrays for the 2D projected coordinates (must have room for nv)
 */
static void projectToTangentPlane(Vec *center, Vec *V, int nv,
                                  double *px, double *py) {
  int i;
  Vec east, north;

  if (fabs(center->z) < 0.9) {
    east.x = -center->y;
    east.y = center->x;
    east.z = 0.0;
  } else {
    east.x = 0.0;
    east.y = center->z;
    east.z = -center->y;
  }
  Normalize(&east);
  Cross(center, &east, &north);
  Normalize(&north);

  for (i = 0; i < nv; ++i) {
    px[i] = Dot(&V[i], &east);
    py[i] = Dot(&V[i], &north);
  }
}

/*
 * Sutherland-Hodgman polygon clipping in 2D.
 * Clips subject polygon (sx, sy, sn) against clip polygon (cx, cy, cn).
 * Both must be convex and counter-clockwise.
 * Returns the number of output vertices in (ox, oy).
 */
static int clipPolygon2D(
    const double *sx, const double *sy, int sn,
    const double *cx, const double *cy, int cn,
    double *ox, double *oy) {
  double tmpx[2][16], tmpy[2][16];
  int cur = 0, nxt, n, nout, i, j, jnext, inext;
  double ex, ey, s1, s2, t;

  for (i = 0; i < sn; ++i) {
    tmpx[0][i] = sx[i];
    tmpy[0][i] = sy[i];
  }
  n = sn;

  for (j = 0; j < cn; ++j) {
    if (n == 0)
      break;
    jnext = (j + 1) % cn;
    ex = cx[jnext] - cx[j];
    ey = cy[jnext] - cy[j];
    nxt = 1 - cur;
    nout = 0;

    for (i = 0; i < n; ++i) {
      inext = (i + 1) % n;
      s1 = cross2d(ex, ey, tmpx[cur][i] - cx[j], tmpy[cur][i] - cy[j]);
      s2 = cross2d(ex, ey, tmpx[cur][inext] - cx[j], tmpy[cur][inext] - cy[j]);

      if (s1 >= 0) {
        tmpx[nxt][nout] = tmpx[cur][i];
        tmpy[nxt][nout] = tmpy[cur][i];
        ++nout;
        if (s2 < 0) {
          t = s1 / (s1 - s2);
          tmpx[nxt][nout] = tmpx[cur][i] + t * (tmpx[cur][inext] - tmpx[cur][i]);
          tmpy[nxt][nout] = tmpy[cur][i] + t * (tmpy[cur][inext] - tmpy[cur][i]);
          ++nout;
        }
      } else if (s2 > 0) {
        t = s1 / (s1 - s2);
        tmpx[nxt][nout] = tmpx[cur][i] + t * (tmpx[cur][inext] - tmpx[cur][i]);
        tmpy[nxt][nout] = tmpy[cur][i] + t * (tmpy[cur][inext] - tmpy[cur][i]);
        ++nout;
      }
    }

    cur = nxt;
    n = nout;
  }

  for (i = 0; i < n; ++i) {
    ox[i] = tmpx[cur][i];
    oy[i] = tmpy[cur][i];
  }
  return n;
}

/*
 * Sets up the polygons, runs the overlap computation, and returns the area of overlap.
 */
double computeOverlap(double *ilon, double *ilat, double *olon, double *olat,
                      int energyMode, double refArea, double *areaRatio) {
  int i;
  Vec P[8], Q[8], V[16];
  int nv;

  *areaRatio = 1.;

  nv = 0;

  if (DEBUG >= 4) {
    printf("Input (P):\n");
    for (i = 0; i < 4; ++i)
      printf("%10.6f %10.6f\n", ilon[i], ilat[i]);

    printf("\nOutput (Q):\n");
    for (i = 0; i < 4; ++i)
      printf("%10.6f %10.6f\n", olon[i], olat[i]);

    printf("\n");
    fflush(stdout);
  }

  for (i = 0; i < 4; ++i) {
    P[i].x = cos(ilon[i]) * cos(ilat[i]);
    P[i].y = sin(ilon[i]) * cos(ilat[i]);
    P[i].z = sin(ilat[i]);
  }

  for (i = 0; i < 4; ++i) {
    Q[i].x = cos(olon[i]) * cos(olat[i]);
    Q[i].y = sin(olon[i]) * cos(olat[i]);
    Q[i].z = sin(olat[i]);
  }

  if (energyMode) {
    for (i = 0; i < 4; ++i)
      V[i] = P[i];

    *areaRatio = PolygonArea(4, V) / refArea;
  }

  // For small pixels, the spherical intersection suffers from numerical
  // precision loss. Instead, project onto a local tangent plane and do the
  // entire overlap computation in 2D.
  {
    Vec all[8];
    Vec centroid;
    double max_dist_sq, dx, dy, dz, d2;

    for (i = 0; i < 4; ++i) {
      all[i] = P[i];
      all[i + 4] = Q[i];
    }
    centroid.x = centroid.y = centroid.z = 0;
    for (i = 0; i < 8; ++i) {
      centroid.x += all[i].x;
      centroid.y += all[i].y;
      centroid.z += all[i].z;
    }
    Normalize(&centroid);

    max_dist_sq = 0;
    for (i = 0; i < 8; ++i) {
      dx = all[i].x - centroid.x;
      dy = all[i].y - centroid.y;
      dz = all[i].z - centroid.z;
      d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > max_dist_sq)
        max_dist_sq = d2;
    }

    if (max_dist_sq < 1e-8) {
      double px[4], py[4], qx[4], qy[4];
      double ox[16], oy[16];
      int noverlap;

      projectToTangentPlane(&centroid, P, 4, px, py);
      projectToTangentPlane(&centroid, Q, 4, qx, qy);

      ensureCCW2D(px, py, 4);
      ensureCCW2D(qx, qy, 4);

      if (energyMode) {
        *areaRatio = polyArea2D(px, py, 4) / refArea;
      }

      noverlap = clipPolygon2D(px, py, 4, qx, qy, 4, ox, oy);

      if (DEBUG >= 4) {
        printf("computeOverlap(): using planar approximation, "
               "noverlap = %d\n", noverlap);
        fflush(stdout);
      }

      {
        double parea = polyArea2D(ox, oy, noverlap);
        if (mNaN(parea) || parea < 0.)
          parea = 0.;
        return parea;
      }
    }
  }

  EnsureCounterClockWise(P);
  EnsureCounterClockWise(Q);

  ComputeIntersection(P, Q, V, &nv);

  return PolygonArea(nv, V);
}

void EnsureCounterClockWise(Vec *V) {

  // Make sure that the polygon is counter-clockwise. The two diagonals give the
  // direction of a convex quadrilateral, also if two neighbouring corners are
  // equal, as in a pixel that touches a pole.

  Vec S1, S2, C;
  double dir;
  double tmp;

  S1.x = V[2].x - V[0].x;
  S1.y = V[2].y - V[0].y;
  S1.z = V[2].z - V[0].z;

  S2.x = V[3].x - V[1].x;
  S2.y = V[3].y - V[1].y;
  S2.z = V[3].z - V[1].z;

  Cross(&S1, &S2, &C);

  dir = Dot(&V[0], &C);

  if (dir < 0) {
    tmp = V[2].x;
    V[2].x = V[0].x;
    V[0].x = tmp;
    tmp = V[2].y;
    V[2].y = V[0].y;
    V[0].y = tmp;
    tmp = V[2].z;
    V[2].z = V[0].z;
    V[0].z = tmp;
  }

}

/*
 * Find the polygon defining the area of overlap
 * between the two input polygons P and Q.
 *
 * Sutherland-Hodgman clipping on the sphere: P is cut by the great circle
 * through each edge of Q in turn. Both polygons must be convex and
 * counter-clockwise. Corners that fall on an edge and edges that coincide are
 * no special case: a corner on the great circle is kept and starts no crossing.
 */
void ComputeIntersection(Vec *P, Vec *Q, Vec *V, int *nv) {
  Vec tmp[2][20];
  Vec Qdir, edge;
  Vec *a, *b, *out;
  double sa, sb;
  int cur = 0;
  int i, iq, n, nout, inside;

  for (i = 0; i < NP; ++i)
    tmp[0][i] = P[i];
  n = NP;

  for (iq = 0; iq < NQ; ++iq) {
    // The vector Qdir points to the inside of the edge. Taking the second
    // corner relative to the first keeps its precision for short edges.
    // Two equal corners do not define an edge.
    b = &Q[(iq + 1) % NQ];
    edge.x = b->x - Q[iq].x;
    edge.y = b->y - Q[iq].y;
    edge.z = b->z - Q[iq].z;
    if (Cross(&Q[iq], &edge, &Qdir) == 0)
      continue;
    Normalize(&Qdir);

    out = tmp[1 - cur];
    nout = 0;
    inside = 0;

    for (i = 0; i < n; ++i) {
      a = &tmp[cur][i];
      b = &tmp[cur][(i + 1) % n];
      sa = Dot(&Qdir, a);
      sb = Dot(&Qdir, b);
      if (fabs(sa) < ON_EDGE)
        sa = 0;
      if (fabs(sb) < ON_EDGE)
        sb = 0;

      if (sa > 0)
        inside = 1;

      if (sa >= 0)
        out[nout++] = *a;

      if ((sa > 0 && sb < 0) || (sa < 0 && sb > 0)) {
        // The chord from a to b crosses the plane of the great circle here
        out[nout].x = fabs(sb) * a->x + fabs(sa) * b->x;
        out[nout].y = fabs(sb) * a->y + fabs(sa) * b->y;
        out[nout].z = fabs(sb) * a->z + fabs(sa) * b->z;
        Normalize(&out[nout]);
        ++nout;
      }
    }

    cur = 1 - cur;
    // A polygon that only touches the edge from outside does not overlap
    n = inside ? nout : 0;
  }

  // Convex pixels leave at most 8 corners. Self-crossing pixels can leave
  // more: 6, 9, 13 and at most 19 after the four cuts.
  if (n > 15)
    n = 15;

  for (i = 0; i < n; ++i)
    V[i] = tmp[cur][i];
  *nv = n;
}

/*
 * Vector cross product.
 */
int Cross(Vec *v1, Vec *v2, Vec *v3) {
  v3->x = v1->y * v2->z - v2->y * v1->z;
  v3->y = -v1->x * v2->z + v2->x * v1->z;
  v3->z = v1->x * v2->y - v2->x * v1->y;

  if (fabs(v3->x) < 1.e-18 && fabs(v3->y) < 1.e-18 && fabs(v3->z) < 1.e-18)
    return 0;

  return 1;
}

/*
 * Vector dot product.
 */
double Dot(Vec *a, Vec *b) {
  double sum = 0.0;

  sum = a->x * b->x + a->y * b->y + a->z * b->z;

  return sum;
}

/*
 * Normalize the vector
 */
double Normalize(Vec *v) {
  double len;

  len = sqrt(v->x * v->x + v->y * v->y + v->z * v->z);

  if (len == 0.)
    len = 1.;

  v->x = v->x / len;
  v->y = v->y / len;
  v->z = v->z / len;

  return len;
}

/*
 * Area of a convex polygon on the sphere, as a fan of triangles from its first
 * corner. Eriksson (1990) gives the solid angle E of a triangle of unit vectors
 *
 *   tan(E / 2) = a . (b x c) / (1 + a . b + b . c + c . a)
 *
 * With the corners taken relative to a, the triple product keeps its precision
 * for small triangles. Coinciding corners add nothing.
 */
double PolygonArea(int nv, Vec *V) {
  int i;
  double area = 0;
  Vec b, c, n;

  for (i = 1; i < nv - 1; ++i) {
    b.x = V[i].x - V[0].x;
    b.y = V[i].y - V[0].y;
    b.z = V[i].z - V[0].z;
    c.x = V[i + 1].x - V[0].x;
    c.y = V[i + 1].y - V[0].y;
    c.z = V[i + 1].z - V[0].z;
    Cross(&b, &c, &n);

    area += 2 * atan2(Dot(&V[0], &n), 1 + Dot(&V[0], &V[i])
                      + Dot(&V[i], &V[i + 1]) + Dot(&V[i + 1], &V[0]));
  }

  if (mNaN(area) || area < 0.)
    area = 0.;

  return area;
}
