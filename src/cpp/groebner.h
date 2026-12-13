#ifndef MPH_GROEBNER_INCLUDED
#define MPH_GROEBNER_INCLUDED

#include <utility>
#include <vector>

#include "grade.h"
#include "matrix.h"
#include "signatureColumn.h"

bool cmpID(const signature_t& lhs, const signature_t& rhs);
void insert_sorted(std::vector<signature_t>& cont, signature_t value);

Matrix compute_minimal_generating_set(Matrix& generators);

std::pair<Matrix, Matrix> computeGroebnerBases(std::vector<SignatureColumn>& columns);
std::pair<Matrix, Matrix> computeGroebnerBases_gradeopt_min(std::vector<SignatureColumn>& columns);

Matrix computeKernel_2p(std::vector<SignatureColumn>& columns);

#endif // MPH_GROEBNER_INCLUDED
