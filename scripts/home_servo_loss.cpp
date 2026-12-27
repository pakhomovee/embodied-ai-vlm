// Offline search only. Approximate the implicit drive by a first-order filter.
// Each row holds command, gravity, reset, sample weight, encoder, distal gravity.
// Only the loss reads encoder feedback. Full validation always runs PhysX.
#include <algorithm>
#include <cmath>

extern "C" double loss(int n, const double *x, const double *p, double tau) {
    const int lag = int(p[0]);
    const double frac = p[0] - lag;
    double rotor = 0, cmd = 0, speed = 0, start = 0, q = 0, score = 0, den = 0;
    int reset = 0;
    for (int i = 0; i < n; ++i, x += 6) {
        if (x[2]) {
            start = rotor = cmd = q = x[0];
            speed = 0;
            reset = i;
        }
        double delayed = (i-reset > lag)
            ? x[-6*lag] * (1-frac) + x[-6*lag-6] * frac : start;
        double dc = (delayed - cmd) * p[1];
        cmd += dc;
        double slip = std::abs(dc) / (std::abs(dc) + p[2]);
        double flex = p[3]*x[1] + p[4]*x[5];
        double width = (p[5] + p[6]*std::abs(x[1])) * (1-p[7]*slip);
        double err = cmd + p[8] - flex*(1+p[9]*slip) - rotor + p[10]*speed;
        speed = (err - std::clamp(err, -width, width)) * p[11];
        rotor += speed;
        q += (rotor-q) / (tau*240+1);
        if (x[3] > 0) {
            double e = q - x[4];
            score += x[3] * (std::sqrt(e*e+0.01)-0.1);
            den += x[3];
        }
    }
    return score / den;
}
