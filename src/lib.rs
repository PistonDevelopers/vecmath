#![deny(missing_docs)]

//! A simple and generic library for vector math.
//!
//! Notice that row major is mathematical standard,
//! while OpenGL uses column major format.
//! This library supports both formats, prefixing functions with 'row_' or 'col_'.
//!
//! For row major affine transforms, use `Matrix2x3` (2D) and `Matrix3x4` (3D).
//! For column major affine transforms, use `Matrix3x2` (2D) and `Matrix4x3` (3D).
//!
//! If you are using `Matrix3` or `Matrix4`,
//! then you need to pick either row or column major.
//!
//! Notice that there are two kinds of transforms: Positions and vectors.
//! The vector transforms ignores the translate component.
//! For example, `row_mat2x3_transform_pos2` transforms a position.
//! `row_mat2x3_transform_vec2` transforms a vector.

extern crate float;

use std::ops::{ Add, Mul, Neg, Sub, Div };

pub mod traits;

/// A 2D vector.
pub type Vector2<T> = [T; 2];

/// A 3D vector.
pub type Vector3<T> = [T; 3];

/// A 4D vector.
pub type Vector4<T> = [T; 4];

/// A 2x3 matrix.
///
/// To multiply two matrices use `row_mat2x3_mul`.
pub type Matrix2x3<T> = [[T; 3]; 2];

/// A 3x2 matrix.
///
/// To multiply two matrices use `col_mat3x2_mul`.
pub type Matrix3x2<T> = [[T; 2]; 3];

/// A 3x3 matrix.
///
/// To multiply two matrices use `row_mat3_mul` or `col_mat3_mul`.
pub type Matrix3<T> = [[T; 3]; 3];

/// A 3x4 matrix.
///
/// To multiply two matrices use `row_mat3x4_mul`.
pub type Matrix3x4<T> = [[T; 4]; 3];

/// A 4x3 matrix.
///
/// To multiply two matrices use `col_mat4x3_mul`.
///
/// This format can also store vertices of a quad.
pub type Matrix4x3<T> = [[T; 3]; 4];

/// A 4x4 matrix.
///
/// To multiply two matrices use `row_mat4_mul` or `col_mat4_mul`.
pub type Matrix4<T> = [[T; 4]; 4];

/// Computes column vector in column matrix product.
///
/// The semantics of the order is the same as for row matrices.
#[inline(always)]
pub fn col_mat3x2_mul_col<T>(
    a: Matrix3x2<T>,
    b: Matrix3x2<T>,
    i: usize
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(col_mat3x2_row(a, 0), b[i]),
        vec3_dot_vec2(col_mat3x2_row(a, 1), b[i])
    ]
}

/// Computes column vector in column matrix product.
///
/// The semantics of the order is the same as for row matrices.
#[inline(always)]
pub fn col_mat3_mul_col<T>(
    a: Matrix3<T>,
    b: Matrix3<T>,
    i: usize
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot(col_mat3_row(a, 0), b[i]),
        vec3_dot(col_mat3_row(a, 1), b[i]),
        vec3_dot(col_mat3_row(a, 2), b[i])
    ]
}

/// Computes column vector in column matrix product.
///
/// The semantics of the order is the same as for row matrices.
#[inline(always)]
pub fn col_mat4x3_mul_col<T>(
    a: Matrix4x3<T>,
    b: Matrix4x3<T>,
    i: usize
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_vec3(col_mat4x3_row(a, 0), b[i]),
        vec4_dot_vec3(col_mat4x3_row(a, 1), b[i]),
        vec4_dot_vec3(col_mat4x3_row(a, 2), b[i])
    ]
}

/// Computes column vector in column matrix product.
///
/// The semantics of the order is the same as for row matrices.
#[inline(always)]
pub fn col_mat4_mul_col<T>(
    a: Matrix4<T>,
    b: Matrix4<T>,
    i: usize
) -> Vector4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot(col_mat4_row(a, 0), b[i]),
        vec4_dot(col_mat4_row(a, 1), b[i]),
        vec4_dot(col_mat4_row(a, 2), b[i]),
        vec4_dot(col_mat4_row(a, 3), b[i])
    ]
}

/// Computes row vector in row matrix product.
#[inline(always)]
pub fn row_mat2x3_mul_row<T>(
    a: Matrix2x3<T>,
    b: Matrix2x3<T>,
    i: usize
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(a[i], row_mat2x3_col(b, 0)),
        vec3_dot_vec2(a[i], row_mat2x3_col(b, 1)),
        vec3_dot_pos2(a[i], row_mat2x3_col(b, 2))
    ]
}

/// Computes row vector in row matrix product.
#[inline(always)]
pub fn row_mat3_mul_row<T>(
    a: Matrix3<T>,
    b: Matrix3<T>,
    i: usize
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot(a[i], row_mat3_col(b, 0)),
        vec3_dot(a[i], row_mat3_col(b, 1)),
        vec3_dot(a[i], row_mat3_col(b, 2)),
    ]
}

/// Computes row vector in row matrix product.
#[inline(always)]
pub fn row_mat3x4_mul_row<T>(
    a: Matrix3x4<T>,
    b: Matrix3x4<T>,
    i: usize
) -> Vector4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_vec3(a[i], row_mat3x4_col(b, 0)),
        vec4_dot_vec3(a[i], row_mat3x4_col(b, 1)),
        vec4_dot_vec3(a[i], row_mat3x4_col(b, 2)),
        vec4_dot_pos3(a[i], row_mat3x4_col(b, 3))
    ]
}

/// Computes row vector in row matrix product.
#[inline(always)]
pub fn row_mat4_mul_row<T>(
    a: Matrix4<T>,
    b: Matrix4<T>,
    i: usize
) -> Vector4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot(a[i], row_mat4_col(b, 0)),
        vec4_dot(a[i], row_mat4_col(b, 1)),
        vec4_dot(a[i], row_mat4_col(b, 2)),
        vec4_dot(a[i], row_mat4_col(b, 3))
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn col_mat3x2_mul<T>(
    a: Matrix3x2<T>,
    b: Matrix3x2<T>
) -> Matrix3x2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        col_mat3x2_mul_col(a, b, 0),
        col_mat3x2_mul_col(a, b, 1),
        col_mat3x2_mul_col(a, b, 2)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn col_mat3_mul<T>(
    a: Matrix3<T>,
    b: Matrix3<T>
) -> Matrix3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        col_mat3_mul_col(a, b, 0),
        col_mat3_mul_col(a, b, 1),
        col_mat3_mul_col(a, b, 2)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn col_mat4x3_mul<T>(
    a: Matrix4x3<T>,
    b: Matrix4x3<T>
) -> Matrix4x3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        col_mat4x3_mul_col(a, b, 0),
        col_mat4x3_mul_col(a, b, 1),
        col_mat4x3_mul_col(a, b, 2),
        col_mat4x3_mul_col(a, b, 3)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn col_mat4_mul<T>(
    a: Matrix4<T>,
    b: Matrix4<T>
) -> Matrix4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        col_mat4_mul_col(a, b, 0),
        col_mat4_mul_col(a, b, 1),
        col_mat4_mul_col(a, b, 2),
        col_mat4_mul_col(a, b, 3)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn row_mat2x3_mul<T>(
    a: Matrix2x3<T>,
    b: Matrix2x3<T>
) -> Matrix2x3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        row_mat2x3_mul_row(a, b, 0),
        row_mat2x3_mul_row(a, b, 1),
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn row_mat3_mul<T>(
    a: Matrix3<T>,
    b: Matrix3<T>
) -> Matrix3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        row_mat3_mul_row(a, b, 0),
        row_mat3_mul_row(a, b, 1),
        row_mat3_mul_row(a, b, 2)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn row_mat3x4_mul<T>(
    a: Matrix3x4<T>,
    b: Matrix3x4<T>
) -> Matrix3x4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        row_mat3x4_mul_row(a, b, 0),
        row_mat3x4_mul_row(a, b, 1),
        row_mat3x4_mul_row(a, b, 2)
    ]
}

/// Multiplies two matrices.
#[inline(always)]
pub fn row_mat4_mul<T>(
    a: Matrix4<T>,
    b: Matrix4<T>
) -> Matrix4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        row_mat4_mul_row(a, b, 0),
        row_mat4_mul_row(a, b, 1),
        row_mat4_mul_row(a, b, 2),
        row_mat4_mul_row(a, b, 3)
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat2x3_id<T>() -> Matrix2x3<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero, zero],
        [zero, one, zero]
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat3x2_id<T>() -> Matrix3x2<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero],
        [zero, one],
        [zero, zero]
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat3_id<T>() -> Matrix3<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero, zero],
        [zero, one, zero],
        [zero, zero, one]
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat3x4_id<T>() -> Matrix3x4<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero, zero, zero],
        [zero, one, zero, zero],
        [zero, zero, one, zero]
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat4x3_id<T>() -> Matrix4x3<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero, zero],
        [zero, one, zero],
        [zero, zero, one],
        [zero, zero, zero]
    ]
}

/// Constructs identity matrix.
#[inline(always)]
pub fn mat4_id<T>() -> Matrix4<T>
    where T: Copy + traits::One + traits::Zero
{
    let one = T::one();
    let zero = T::zero();
    [
        [one, zero, zero, zero],
        [zero, one, zero, zero],
        [zero, zero, one, zero],
        [zero, zero, zero, one]
    ]
}

/// Converts to another vector type.
#[inline(always)]
pub fn vec2_cast<T, U>(a: Vector2<T>) -> Vector2<U>
    where T: Copy + traits::Cast<U>
{
    [
        a[0].cast(),
        a[1].cast()
    ]
}

/// Converts to another vector type.
#[inline(always)]
pub fn vec3_cast<T, U>(a: Vector3<T>) -> Vector3<U>
    where T: Copy + traits::Cast<U>
{
    [
        a[0].cast(),
        a[1].cast(),
        a[2].cast()
    ]
}

/// Converts to another vector type.
#[inline(always)]
pub fn vec4_cast<T, U>(a: Vector4<T>) -> Vector4<U>
    where T: Copy + traits::Cast<U>
{
    [
        a[0].cast(),
        a[1].cast(),
        a[2].cast(),
        a[3].cast()
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat2x3_cast<T, U>(mat: Matrix2x3<T>) -> Matrix2x3<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec3_cast(mat[0]),
        vec3_cast(mat[1])
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat3x2_cast<T, U>(mat: Matrix3x2<T>) -> Matrix3x2<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec2_cast(mat[0]),
        vec2_cast(mat[1]),
        vec2_cast(mat[2])
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat3_cast<T, U>(mat: Matrix3<T>) -> Matrix3<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec3_cast(mat[0]),
        vec3_cast(mat[1]),
        vec3_cast(mat[2])
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat3x4_cast<T, U>(m: Matrix3x4<T>) -> Matrix3x4<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec4_cast(m[0]),
        vec4_cast(m[1]),
        vec4_cast(m[2])
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat4x3_cast<T, U>(m: Matrix4x3<T>) -> Matrix4x3<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec3_cast(m[0]),
        vec3_cast(m[1]),
        vec3_cast(m[2]),
        vec3_cast(m[3])
    ]
}

/// Converts to another matrix type.
#[inline(always)]
pub fn mat4_cast<T, U>(m: Matrix4<T>) -> Matrix4<U>
    where T: Copy + traits::Cast<U>
{
    [
        vec4_cast(m[0]),
        vec4_cast(m[1]),
        vec4_cast(m[2]),
        vec4_cast(m[3])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn vec2_sub<T>(a: Vector2<T>, b: Vector2<T>) -> Vector2<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        a[0] - b[0],
        a[1] - b[1],
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn vec3_sub<T>(a: Vector3<T>, b: Vector3<T>) -> Vector3<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn vec4_sub<T>(a: Vector4<T>, b: Vector4<T>) -> Vector4<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3]
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat2x3_sub<T>(a: Matrix2x3<T>, b: Matrix2x3<T>) -> Matrix2x3<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec3_sub(a[0], b[0]),
        vec3_sub(a[1], b[1])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat3x2_sub<T>(a: Matrix3x2<T>, b: Matrix3x2<T>) -> Matrix3x2<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec2_sub(a[0], b[0]),
        vec2_sub(a[1], b[1]),
        vec2_sub(a[2], b[2])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat3_sub<T>(a: Matrix3<T>, b: Matrix3<T>) -> Matrix3<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec3_sub(a[0], b[0]),
        vec3_sub(a[1], b[1]),
        vec3_sub(a[2], b[2])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat3x4_sub<T>(a: Matrix3x4<T>, b: Matrix3x4<T>) -> Matrix3x4<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec4_sub(a[0], b[0]),
        vec4_sub(a[1], b[1]),
        vec4_sub(a[2], b[2])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat4x3_sub<T>(a: Matrix4x3<T>, b: Matrix4x3<T>) -> Matrix4x3<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec3_sub(a[0], b[0]),
        vec3_sub(a[1], b[1]),
        vec3_sub(a[2], b[2]),
        vec3_sub(a[3], b[3])
    ]
}

/// Subtracts 'b' from 'a'.
#[inline(always)]
pub fn mat4_sub<T>(a: Matrix4<T>, b: Matrix4<T>) -> Matrix4<T>
    where T: Copy + Sub<T, Output = T>
{
    [
        vec4_sub(a[0], b[0]),
        vec4_sub(a[1], b[1]),
        vec4_sub(a[2], b[2]),
        vec4_sub(a[3], b[3])
    ]
}

/// Adds two vectors.
#[inline(always)]
pub fn vec2_add<T>(a: Vector2<T>, b: Vector2<T>) -> Vector2<T>
    where T: Copy + Add<T, Output = T>
{
    [
        a[0] + b[0],
        a[1] + b[1],
    ]
}

/// Adds two vectors.
#[inline(always)]
pub fn vec3_add<T>(a: Vector3<T>, b: Vector3<T>) -> Vector3<T>
    where T: Copy + Add<T, Output = T>
{
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2]
    ]
}

/// Adds two vectors.
#[inline(always)]
pub fn vec4_add<T>(a: Vector4<T>, b: Vector4<T>) -> Vector4<T>
    where T: Copy + Add<T, Output = T>
{
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3]
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat2x3_add<T>(a: Matrix2x3<T>, b: Matrix2x3<T>) -> Matrix2x3<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec3_add(a[0], b[0]),
        vec3_add(a[1], b[1])
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat3x2_add<T>(a: Matrix3x2<T>, b: Matrix3x2<T>) -> Matrix3x2<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec2_add(a[0], b[0]),
        vec2_add(a[1], b[1]),
        vec2_add(a[2], b[2])
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat3_add<T>(a: Matrix3<T>, b: Matrix3<T>) -> Matrix3<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec3_add(a[0], b[0]),
        vec3_add(a[1], b[1]),
        vec3_add(a[2], b[2])
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat3x4_add<T>(a: Matrix3x4<T>, b: Matrix3x4<T>) -> Matrix3x4<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec4_add(a[0], b[0]),
        vec4_add(a[1], b[1]),
        vec4_add(a[2], b[2])
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat4x3_add<T>(a: Matrix4x3<T>, b: Matrix4x3<T>) -> Matrix4x3<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec3_add(a[0], b[0]),
        vec3_add(a[1], b[1]),
        vec3_add(a[2], b[2]),
        vec3_add(a[3], b[3])
    ]
}

/// Adds two matrices.
#[inline(always)]
pub fn mat4_add<T>(a: Matrix4<T>, b: Matrix4<T>) -> Matrix4<T>
    where T: Copy + Add<T, Output = T>
{
    [
        vec4_add(a[0], b[0]),
        vec4_add(a[1], b[1]),
        vec4_add(a[2], b[2]),
        vec4_add(a[3], b[3])
    ]
}

/// Multiplies two vectors component wise.
#[inline(always)]
pub fn vec2_mul<T>(a: Vector2<T>, b: Vector2<T>) -> Vector2<T>
    where T: Copy + Mul<T, Output = T>
{
    [a[0] * b[0], a[1] * b[1]]
}

/// Multiplies two vectors component wise.
#[inline(always)]
pub fn vec3_mul<T>(a: Vector3<T>, b: Vector3<T>) -> Vector3<T>
    where T: Copy + Mul<T, Output = T>
{
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

/// Multiplies two vectors component wise.
#[inline(always)]
pub fn vec4_mul<T>(a: Vector4<T>, b: Vector4<T>) -> Vector4<T>
    where T: Copy + Mul<T, Output = T>
{
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

/// Computes the dot product.
#[inline(always)]
pub fn vec2_dot<T>(a: Vector2<T>, b: Vector2<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * b[0] + a[1] * b[1]
}

/// Computes the dot product.
#[inline(always)]
pub fn vec3_dot<T>(a: Vector3<T>, b: Vector3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes the dot product.
#[inline(always)]
pub fn vec4_dot<T>(a: Vector4<T>, b: Vector4<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Computes the square length of a vector.
#[inline(always)]
pub fn vec2_square_len<T>(a: Vector2<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * a[0] + a[1] * a[1]
}

/// Computes the square length of a vector.
#[inline(always)]
pub fn vec3_square_len<T>(a: Vector3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// Computes the square length of a vector.
#[inline(always)]
pub fn vec4_square_len<T>(a: Vector4<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]
}

/// Computes the cross product.
#[inline(always)]
pub fn vec2_cross<T>(a: Vector2<T>, b: Vector2<T>) -> T
    where T: Copy + Mul<T, Output = T> + Sub<T, Output = T>
{
    a[0] * b[1] - a[1] * b[0]
}

/// Computes the cross product.
#[inline(always)]
pub fn vec3_cross<T>(a: Vector3<T>, b: Vector3<T>) -> Vector3<T>
    where T: Copy + Mul<T, Output = T> + Sub<T, Output = T>
{
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    ]
}

/// Multiplies the vector with a scalar.
#[inline(always)]
pub fn vec2_scale<T>(a: Vector2<T>, b: T) -> Vector2<T>
    where T: Copy + Mul<T, Output = T>
{
    [
        a[0] * b,
        a[1] * b
    ]
}

/// Multiplies the vector with a scalar.
#[inline(always)]
pub fn vec3_scale<T>(a: Vector3<T>, b: T) -> Vector3<T>
    where T: Copy + Mul<T, Output = T>
{
    [
        a[0] * b,
        a[1] * b,
        a[2] * b
    ]
}

/// Multiplies the vector with a scalar.
#[inline(always)]
pub fn vec4_scale<T>(a: Vector4<T>, b: T) -> Vector4<T>
    where T: Copy + Mul<T, Output = T>
{
    [
        a[0] * b,
        a[1] * b,
        a[2] * b,
        a[3] * b
    ]
}

/// Negates the vector.
#[inline(always)]
pub fn vec2_neg<T>(a: Vector2<T>) -> Vector2<T>
    where T: Copy + Neg<Output = T>
{
    [-a[0], -a[1]]
}

/// Negates the vector.
#[inline(always)]
pub fn vec3_neg<T>(a: Vector3<T>) -> Vector3<T>
    where T: Copy + Neg<Output = T>
{
    [-a[0], -a[1], -a[2]]
}

/// Negates the vector.
#[inline(always)]
pub fn vec4_neg<T>(a: Vector4<T>) -> Vector4<T>
    where T: Copy + Neg<Output = T>
{
    [-a[0], -a[1], -a[2], -a[3]]
}

/// Computes the length of vector.
#[inline(always)]
pub fn vec2_len<T>(a: Vector2<T>) -> T
    where T: Copy + traits::Sqrt + Add<T, Output = T> + Mul<T, Output = T>
{
    vec2_square_len(a).sqrt()
}

/// Computes the length of vector.
#[inline(always)]
pub fn vec3_len<T>(a: Vector3<T>) -> T
    where T: Copy + traits::Sqrt + Add<T, Output = T> + Mul<T, Output = T>
{
    vec3_square_len(a).sqrt()
}

/// Computes the length of vector.
#[inline(always)]
pub fn vec4_len<T>(a: Vector4<T>) -> T
    where T: Copy + traits::Sqrt + Add<T, Output = T> + Mul<T, Output = T>
{
    vec4_square_len(a).sqrt()
}

/// Computes the inverse length of a vector.
#[inline(always)]
pub fn vec2_inv_len<T>(a: Vector2<T>) -> T
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / vec2_len(a)
}

/// Computes the inverse length of a vector.
#[inline(always)]
pub fn vec3_inv_len<T>(a: Vector3<T>) -> T
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / vec3_len(a)
}

/// Computes the inverse length of a vector.
#[inline(always)]
pub fn vec4_inv_len<T>(a: Vector4<T>) -> T
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / vec4_len(a)
}

/// Computes the normalized.
#[inline(always)]
pub fn vec2_normalized<T>(a: Vector2<T>) -> Vector2<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    vec2_scale(a, vec2_inv_len(a))
}

/// Computes the normalized.
#[inline(always)]
pub fn vec3_normalized<T>(a: Vector3<T>) -> Vector3<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    vec3_scale(a, vec3_inv_len(a))
}

/// Computes the normalized.
#[inline(always)]
pub fn vec4_normalized<T>(a: Vector4<T>) -> Vector4<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T>
{
    vec4_scale(a, vec4_inv_len(a))
}

/// Computes the normalized difference between two vectors.
///
/// This is often used to get direction from 'b' to 'a'.
#[inline(always)]
pub fn vec2_normalized_sub<T>(
    a: Vector2<T>,
    b: Vector2<T>
) -> Vector2<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Div<T, Output = T> + Sub<T, Output = T>
{
    vec2_normalized(vec2_sub(a, b))
}

/// Computes the normalized difference between two vectors.
///
/// This is often used to get direction from 'b' to 'a'.
#[inline(always)]
pub fn vec3_normalized_sub<T>(
    a: Vector3<T>,
    b: Vector3<T>
) -> Vector3<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Sub<T, Output = T> + Div<T, Output = T>
{
    vec3_normalized(vec3_sub(a, b))
}

/// Computes the normalized difference between two vectors.
///
/// This is often used to get direction from 'b' to 'a'.
#[inline(always)]
pub fn vec4_normalized_sub<T>(
    a: Vector4<T>,
    b: Vector4<T>
) -> Vector4<T>
    where T: Copy + traits::One + traits::Sqrt + Add<T, Output = T>
        + Mul<T, Output = T> + Sub<T, Output = T> + Div<T, Output = T>
{
    vec4_normalized(vec4_sub(a, b))
}

/// Computes transformed vector component.
///
/// This is used when transforming vectors through matrices.
#[inline(always)]
pub fn vec3_dot_vec2<T>(a: Vector3<T>, b: Vector2<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * b[0] + a[1] * b[1]
}

/// Computes transformed vector component.
///
/// This is used when transforming vectors through matrices.
#[inline(always)]
pub fn vec4_dot_vec3<T>(a: Vector4<T>, b: Vector3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes transformed position component.
///
/// This is used when transforming points through matrices.
#[inline(always)]
pub fn vec3_dot_pos2<T>(a: Vector3<T>, b: Vector2<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    vec3_dot_vec2(a, b) + a[2]
}

/// Computes transformed position component.
///
/// This is used when transforming points through matrices.
#[inline(always)]
pub fn vec4_dot_pos3<T>(a: Vector4<T>, b: Vector3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    vec4_dot_vec3(a, b) + a[3]
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat2x3_col<T: Copy>(mat: Matrix2x3<T>, i: usize) -> Vector2<T> {
    [mat[0][i], mat[1][i]]
}

/// Returns a row vector of a column matrix.
#[inline(always)]
pub fn col_mat2x3_row<T: Copy>(mat: Matrix2x3<T>, i: usize) -> Vector2<T> {
    row_mat2x3_col(mat, i)
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat3x2_col<T: Copy>(a: Matrix3x2<T>, i: usize) -> Vector3<T> {
    [a[0][i], a[1][i], a[2][i]]
}

/// Returns a row vector of a column matrix.
#[inline(always)]
pub fn col_mat3x2_row<T: Copy>(a: Matrix3x2<T>, i: usize) -> Vector3<T> {
    row_mat3x2_col(a, i)
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat3_col<T: Copy>(a: Matrix3<T>, i: usize) -> Vector3<T> {
    [a[0][i], a[1][i], a[2][i]]
}

/// Returns a row vector of a column matrix.
#[inline(always)]
pub fn col_mat3_row<T: Copy>(a: Matrix3<T>, i: usize) -> Vector3<T> {
    row_mat3_col(a, i)
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat3x4_col<T: Copy>(mat: Matrix3x4<T>, i: usize) -> Vector3<T> {
    [mat[0][i], mat[1][i], mat[2][i]]
}

/// Returns a row vector of a column matrix.
#[inline(always)]
pub fn col_mat3x4_row<T: Copy>(mat: Matrix3x4<T>, i: usize) -> Vector3<T> {
    row_mat3x4_col(mat, i)
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat4x3_col<T: Copy>(a: Matrix4x3<T>, i: usize) -> Vector4<T> {
    [a[0][i], a[1][i], a[2][i], a[3][i]]
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn col_mat4x3_row<T: Copy>(a: Matrix4x3<T>, i: usize) -> Vector4<T> {
    row_mat4x3_col(a, i)
}

/// Returns a column vector of a row matrix.
#[inline(always)]
pub fn row_mat4_col<T: Copy>(a: Matrix4<T>, i: usize) -> Vector4<T> {
    [a[0][i], a[1][i], a[2][i], a[3][i]]
}

/// Returns a row vector of a column matrix.
#[inline(always)]
pub fn col_mat4_row<T: Copy>(a: Matrix4<T>, i: usize) -> Vector4<T> {
    row_mat4_col(a, i)
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat2x3_transposed<T: Copy>(a: Matrix2x3<T>) -> Matrix3x2<T> {
    [
        row_mat2x3_col(a, 0),
        row_mat2x3_col(a, 1),
        row_mat2x3_col(a, 2)
    ]
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat3x2_transposed<T: Copy>(a: Matrix3x2<T>) -> Matrix2x3<T> {
    [
        row_mat3x2_col(a, 0),
        row_mat3x2_col(a, 1)
    ]
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat3_transposed<T: Copy>(a: Matrix3<T>) -> Matrix3<T> {
    [
        row_mat3_col(a, 0),
        row_mat3_col(a, 1),
        row_mat3_col(a, 2)
    ]
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat3x4_transposed<T: Copy>(a: Matrix3x4<T>) -> Matrix4x3<T> {
    [
        row_mat3x4_col(a, 0),
        row_mat3x4_col(a, 1),
        row_mat3x4_col(a, 2),
        row_mat3x4_col(a, 3)
    ]
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat4x3_transposed<T: Copy>(a: Matrix4x3<T>) -> Matrix3x4<T> {
    [
        row_mat4x3_col(a, 0),
        row_mat4x3_col(a, 1),
        row_mat4x3_col(a, 2)
    ]
}

/// Constructs the transpose of a matrix.
#[inline(always)]
pub fn mat4_transposed<T: Copy>(a: Matrix4<T>) -> Matrix4<T> {
    [
        row_mat4_col(a, 0),
        row_mat4_col(a, 1),
        row_mat4_col(a, 2),
        row_mat4_col(a, 3)
    ]
}

/// Transforms a 3D vector through a matrix.
#[inline(always)]
pub fn col_mat3_transform<T>(
    mat: Matrix3<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot(col_mat3_row(mat, 0), a),
        vec3_dot(col_mat3_row(mat, 1), a),
        vec3_dot(col_mat3_row(mat, 2), a)
    ]
}

/// Transforms a 4D vector through a matrix.
#[inline(always)]
pub fn col_mat4_transform<T>(
    mat: Matrix4<T>,
    a: Vector4<T>
) -> Vector4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot(col_mat4_row(mat, 0), a),
        vec4_dot(col_mat4_row(mat, 1), a),
        vec4_dot(col_mat4_row(mat, 2), a),
        vec4_dot(col_mat4_row(mat, 3), a)
    ]
}

/// Transforms a 3D vector through a matrix.
#[inline(always)]
pub fn row_mat3_transform<T>(
    mat: Matrix3<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot(mat[0], a),
        vec3_dot(mat[1], a),
        vec3_dot(mat[2], a)
    ]
}

/// Transforms a 4D vector through a matrix.
#[inline(always)]
pub fn row_mat4_transform<T>(
    mat: Matrix4<T>,
    a: Vector4<T>
) -> Vector4<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot(mat[0], a),
        vec4_dot(mat[1], a),
        vec4_dot(mat[2], a),
        vec4_dot(mat[3], a)
    ]
}

/// Transforms a 2D position through matrix.
#[inline(always)]
pub fn row_mat2x3_transform_pos2<T>(
    mat: Matrix2x3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_pos2(mat[0], a),
        vec3_dot_pos2(mat[1], a)
    ]
}

/// Transforms a 2D position through matrix.
#[inline(always)]
pub fn col_mat3x2_transform_pos2<T>(
    mat: Matrix3x2<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_pos2(col_mat3x2_row(mat, 0), a),
        vec3_dot_pos2(col_mat3x2_row(mat, 1), a)
    ]
}

/// Transforms a 2D position through row matrix.
#[inline(always)]
pub fn row_mat3_transform_pos2<T>(
    mat: Matrix3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_pos2(mat[0], a),
        vec3_dot_pos2(mat[1], a)
    ]
}

/// Transforms a 2D position through column matrix.
#[inline(always)]
pub fn col_mat3_transform_pos2<T>(
    mat: Matrix3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_pos2(col_mat3_row(mat, 0), a),
        vec3_dot_pos2(col_mat3_row(mat, 1), a)
    ]
}

/// Transforms a 3D position through matrix.
#[inline(always)]
pub fn row_mat3x4_transform_pos3<T>(
    mat: Matrix3x4<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_pos3(mat[0], a),
        vec4_dot_pos3(mat[1], a),
        vec4_dot_pos3(mat[2], a),
    ]
}

/// Transforms a 3D position through matrix.
#[inline(always)]
pub fn col_mat4x3_transform_pos3<T>(
    mat: Matrix4x3<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_pos3(col_mat4x3_row(mat, 0), a),
        vec4_dot_pos3(col_mat4x3_row(mat, 1), a),
        vec4_dot_pos3(col_mat4x3_row(mat, 2), a)
    ]
}

/// Transforms a 2D vector through matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn row_mat2x3_transform_vec2<T>(
    mat: Matrix2x3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(mat[0], a),
        vec3_dot_vec2(mat[1], a)
    ]
}

/// Transforms a 2D vector through matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn col_mat3x2_transform_vec2<T>(
    mat: Matrix3x2<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(col_mat3x2_row(mat, 0), a),
        vec3_dot_vec2(col_mat3x2_row(mat, 1), a)
    ]
}

/// Transforms a 2D vector through row matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn row_mat3_transform_vec2<T>(
    mat: Matrix3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(mat[0], a),
        vec3_dot_vec2(mat[1], a)
    ]
}

/// Transforms a 2D vector through column matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn col_mat3_transform_vec2<T>(
    mat: Matrix3<T>,
    a: Vector2<T>
) -> Vector2<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec3_dot_vec2(col_mat3_row(mat, 0), a),
        vec3_dot_vec2(col_mat3_row(mat, 1), a)
    ]
}

/// Transforms a 3D vector through matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn row_mat3x4_transform_vec3<T>(
    mat: Matrix3x4<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_vec3(mat[0], a),
        vec4_dot_vec3(mat[1], a),
        vec4_dot_vec3(mat[2], a)
    ]
}

/// Transforms a 3D vector through matrix.
///
/// To include the translate component, use the `transform_pos` variant.
#[inline(always)]
pub fn col_mat4x3_transform_vec3<T>(
    mat: Matrix4x3<T>,
    a: Vector3<T>
) -> Vector3<T>
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T>
{
    [
        vec4_dot_vec3(col_mat4x3_row(mat, 0), a),
        vec4_dot_vec3(col_mat4x3_row(mat, 1), a),
        vec4_dot_vec3(col_mat4x3_row(mat, 2), a)
    ]
}

/// Computes the determinant of a matrix.
pub fn mat2x3_det<T>(mat: Matrix2x3<T>) -> T
    where T: Copy + Mul<T, Output = T> + Sub<T, Output = T>
{
      mat[0][0] * mat[1][1]
    - mat[0][1] * mat[1][0]
}

/// Computes the determinant of a matrix.
pub fn mat3x2_det<T>(mat: Matrix3x2<T>) -> T
    where T: Copy + Mul<T, Output = T> + Sub<T, Output = T>
{
      mat[0][0] * mat[1][1]
    - mat[0][1] * mat[1][0]
}

/// Computes the determinant of a matrix.
#[inline]
pub fn mat3_det<T>(mat: Matrix3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Sub<T, Output = T>
{
      mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
    + mat[0][1] * (mat[1][2] * mat[2][0] - mat[1][0] * mat[2][2])
    + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
}

/// Computes the determinant of a matrix.
#[inline]
pub fn mat3x4_det<T>(mat: Matrix3x4<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Sub<T, Output = T>
{
      mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
    + mat[0][1] * (mat[1][2] * mat[2][0] - mat[1][0] * mat[2][2])
    + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
}

/// Computes the determinant of a matrix.
#[inline]
pub fn mat4x3_det<T>(mat: Matrix4x3<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Sub<T, Output = T>
{
      mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
    + mat[0][1] * (mat[1][2] * mat[2][0] - mat[1][0] * mat[2][2])
    + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
}

/// Computes the determinant of a 4x4 matrix.
#[inline]
pub fn mat4_det<T>(mat: Matrix4<T>) -> T
    where T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Sub<T, Output = T>
{
    let s0 = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    let s1 = mat[0][0] * mat[1][2] - mat[0][2] * mat[1][0];
    let s2 = mat[0][0] * mat[1][3] - mat[0][3] * mat[1][0];
    let s3 = mat[0][1] * mat[1][2] - mat[0][2] * mat[1][1];
    let s4 = mat[0][1] * mat[1][3] - mat[0][3] * mat[1][1];
    let s5 = mat[0][2] * mat[1][3] - mat[0][3] * mat[1][2];

    let c5 = mat[2][2] * mat[3][3] - mat[2][3] * mat[3][2];
    let c4 = mat[2][1] * mat[3][3] - mat[2][3] * mat[3][1];
    let c3 = mat[2][1] * mat[3][2] - mat[2][2] * mat[3][1];
    let c2 = mat[2][0] * mat[3][3] - mat[2][3] * mat[3][0];
    let c1 = mat[2][0] * mat[3][2] - mat[2][2] * mat[3][0];
    let c0 = mat[2][0] * mat[3][1] - mat[2][1] * mat[3][0];

    s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
}

/// Computes inverse determinant of a 2x3 matrix.
#[inline(always)]
pub fn mat2x3_inv_det<T>(mat: Matrix2x3<T>) -> T
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / mat2x3_det(mat)
}

/// Computes inverse determinant of a 3x2 matrix.
#[inline(always)]
pub fn mat3x2_inv_det<T>(mat: Matrix3x2<T>) -> T
    where T: Copy + traits::One + Mul<T, Output = T> + Sub<T, Output = T>
        + Div<T, Output = T>
{
    let one = T::one();
    one / mat3x2_det(mat)
}

/// Computes inverse determinant of a 3x3 matrix.
#[inline(always)]
pub fn mat3_inv_det<T>(mat: Matrix3<T>) -> T
    where T: Copy + traits::One + Mul<T, Output = T> + Sub<T, Output = T>
        + Div<T, Output = T> + Add<T, Output = T>
{
    let one = T::one();
    one / mat3_det(mat)
}

/// Computes inverse determinant of a 3x4 matrix.
#[inline(always)]
pub fn mat3x4_inv_det<T>(mat: Matrix3x4<T>) -> T
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / mat3x4_det(mat)
}

/// Computes inverse determinant of a 4x3 matrix.
#[inline(always)]
pub fn mat4x3_inv_det<T>(mat: Matrix4x3<T>) -> T
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / mat4x3_det(mat)
}

/// Computes the inverse determinant of a 4x4 matrix.
#[inline(always)]
pub fn mat4_inv_det<T>(mat: Matrix4<T>) -> T
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let one = T::one();
    one / mat4_det(mat)
}

/// Computes the inverse of a 2x3 matrix.
pub fn mat2x3_inv<T>(mat: Matrix2x3<T>) -> Matrix2x3<T>
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T> + Neg<Output = T>
{
    let inv_det = mat2x3_inv_det(mat);

    [
        [
              mat[1][1] * inv_det,
            - mat[0][1] * inv_det,
            (
              mat[0][1] * mat[1][2]
            - mat[0][2] * mat[1][1]
            ) * inv_det
        ],
        [
            - mat[1][0] * inv_det,
              mat[0][0] * inv_det,
            (
              mat[0][2] * mat[1][0]
            - mat[0][0] * mat[1][2]
            ) * inv_det,
        ]
    ]
}

/// Computes the inverse of a 3x2 matrix.
pub fn mat3x2_inv<T>(mat: Matrix3x2<T>) -> Matrix3x2<T>
    where T: Copy + traits::One + Mul<T, Output = T> + Sub<T, Output = T>
        + Div<T, Output = T> + Neg<Output = T>
{
    let inv_det = mat3x2_inv_det(mat);

    [
        [
            mat[1][1] * inv_det,
          - mat[0][1] * inv_det
        ],
        [
          - mat[1][0] * inv_det,
            mat[0][0] * inv_det
        ],
        [
            (
                  mat[1][0] * mat[2][1]
                - mat[1][1] * mat[2][0]
            ) * inv_det,
            (
                  mat[0][1] * mat[2][0]
                - mat[0][0] * mat[2][1]
            ) * inv_det
        ]
    ]
}

/// Computes the inverse of a 3x3 matrix.
#[inline]
pub fn mat3_inv<T>(mat: Matrix3<T>) -> Matrix3<T>
    where T: Copy + traits::One + Mul<T, Output = T> + Sub<T, Output = T>
        + Div<T, Output = T> + Add<T, Output = T>
{
    let c00 = mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1];
    let c10 = mat[1][2] * mat[2][0] - mat[1][0] * mat[2][2];
    let c20 = mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0];
    let inv_det = T::one() / (mat[0][0] * c00 + mat[0][1] * c10 + mat[0][2] * c20);

    [
        [
            c00 * inv_det,
            (mat[0][2] * mat[2][1] - mat[0][1] * mat[2][2]) * inv_det,
            (mat[0][1] * mat[1][2] - mat[0][2] * mat[1][1]) * inv_det
        ],
        [
            c10 * inv_det,
            (mat[0][0] * mat[2][2] - mat[0][2] * mat[2][0]) * inv_det,
            (mat[0][2] * mat[1][0] - mat[0][0] * mat[1][2]) * inv_det
        ],
        [
            c20 * inv_det,
            (mat[0][1] * mat[2][0] - mat[0][0] * mat[2][1]) * inv_det,
            (mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]) * inv_det
        ]
    ]
}

/// Computes the inverse of a 3x4 matrix.
#[inline]
pub fn mat3x4_inv<T>(mat: Matrix3x4<T>) -> Matrix3x4<T>
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let p00 = mat[1][1] * mat[2][2];
    let q00 = mat[1][2] * mat[2][1];
    let c00 = p00 - q00;
    let n00 = q00 - p00;

    let p10 = mat[1][2] * mat[2][0];
    let q10 = mat[1][0] * mat[2][2];
    let c10 = p10 - q10;
    let n10 = q10 - p10;

    let p20 = mat[1][0] * mat[2][1];
    let q20 = mat[1][1] * mat[2][0];
    let c20 = p20 - q20;
    let n20 = q20 - p20;

    let inv_det = T::one() / (mat[0][0] * c00 + mat[0][1] * c10 + mat[0][2] * c20);

    let p01 = mat[0][2] * mat[2][1];
    let q01 = mat[0][1] * mat[2][2];
    let p02 = mat[0][1] * mat[1][2];
    let q02 = mat[0][2] * mat[1][1];
    let row0 = [
        c00 * inv_det,
        (p01 - q01) * inv_det,
        (p02 - q02) * inv_det,
        (n00 * mat[0][3] + (q01 - p01) * mat[1][3] + (q02 - p02) * mat[2][3]) * inv_det
    ];

    let p11 = mat[0][0] * mat[2][2];
    let q11 = mat[0][2] * mat[2][0];
    let p12 = mat[0][2] * mat[1][0];
    let q12 = mat[0][0] * mat[1][2];
    let row1 = [
        c10 * inv_det,
        (p11 - q11) * inv_det,
        (p12 - q12) * inv_det,
        (n10 * mat[0][3] + (q11 - p11) * mat[1][3] + (q12 - p12) * mat[2][3]) * inv_det
    ];

    let p21 = mat[0][1] * mat[2][0];
    let q21 = mat[0][0] * mat[2][1];
    let p22 = mat[0][0] * mat[1][1];
    let q22 = mat[0][1] * mat[1][0];
    let row2 = [
        c20 * inv_det,
        (p21 - q21) * inv_det,
        (p22 - q22) * inv_det,
        (n20 * mat[0][3] + (q21 - p21) * mat[1][3] + (q22 - p22) * mat[2][3]) * inv_det
    ];

    [row0, row1, row2]
}

/// Computes the inverse of a 4x3 matrix.
#[inline]
pub fn mat4x3_inv<T>(mat: Matrix4x3<T>) -> Matrix4x3<T>
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let p00 = mat[1][1] * mat[2][2];
    let q00 = mat[1][2] * mat[2][1];
    let c00 = p00 - q00;
    let n00 = q00 - p00;

    let p10 = mat[1][2] * mat[2][0];
    let q10 = mat[1][0] * mat[2][2];
    let c10 = p10 - q10;
    let n10 = q10 - p10;

    let p20 = mat[1][0] * mat[2][1];
    let q20 = mat[1][1] * mat[2][0];
    let c20 = p20 - q20;
    let n20 = q20 - p20;

    let inv_det = T::one() / (mat[0][0] * c00 + mat[0][1] * c10 + mat[0][2] * c20);
    let t0 = (n00 * mat[3][0] + n10 * mat[3][1] + n20 * mat[3][2]) * inv_det;

    let p01 = mat[0][2] * mat[2][1];
    let q01 = mat[0][1] * mat[2][2];
    let p11 = mat[0][0] * mat[2][2];
    let q11 = mat[0][2] * mat[2][0];
    let p21 = mat[0][1] * mat[2][0];
    let q21 = mat[0][0] * mat[2][1];
    let t1 = ((q01 - p01) * mat[3][0] + (q11 - p11) * mat[3][1] + (q21 - p21) * mat[3][2]) * inv_det;

    let p02 = mat[0][1] * mat[1][2];
    let q02 = mat[0][2] * mat[1][1];
    let p12 = mat[0][2] * mat[1][0];
    let q12 = mat[0][0] * mat[1][2];
    let p22 = mat[0][0] * mat[1][1];
    let q22 = mat[0][1] * mat[1][0];
    let t2 = ((q02 - p02) * mat[3][0] + (q12 - p12) * mat[3][1] + (q22 - p22) * mat[3][2]) * inv_det;

    [
        [c00 * inv_det, (p01 - q01) * inv_det, (p02 - q02) * inv_det],
        [c10 * inv_det, (p11 - q11) * inv_det, (p12 - q12) * inv_det],
        [c20 * inv_det, (p21 - q21) * inv_det, (p22 - q22) * inv_det],
        [t0, t1, t2]
    ]
}

/// Computes the inverse of a 4x4 matrix.
#[inline]
pub fn mat4_inv<T>(mat: Matrix4<T>) -> Matrix4<T>
    where T: Copy + traits::One + Add<T, Output = T> + Mul<T, Output = T>
        + Sub<T, Output = T> + Div<T, Output = T>
{
    let s0 = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    let s1 = mat[0][0] * mat[1][2] - mat[0][2] * mat[1][0];
    let s2 = mat[0][0] * mat[1][3] - mat[0][3] * mat[1][0];
    let s3 = mat[0][1] * mat[1][2] - mat[0][2] * mat[1][1];
    let s4 = mat[0][1] * mat[1][3] - mat[0][3] * mat[1][1];
    let s5 = mat[0][2] * mat[1][3] - mat[0][3] * mat[1][2];

    let c5 = mat[2][2] * mat[3][3] - mat[2][3] * mat[3][2];
    let c4 = mat[2][1] * mat[3][3] - mat[2][3] * mat[3][1];
    let c3 = mat[2][1] * mat[3][2] - mat[2][2] * mat[3][1];
    let c2 = mat[2][0] * mat[3][3] - mat[2][3] * mat[3][0];
    let c1 = mat[2][0] * mat[3][2] - mat[2][2] * mat[3][0];
    let c0 = mat[2][0] * mat[3][1] - mat[2][1] * mat[3][0];

    let inv_det = T::one() / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);

    [
        [
            (mat[1][1] * c5 - mat[1][2] * c4 + mat[1][3] * c3) * inv_det,
            (mat[0][2] * c4 - mat[0][1] * c5 - mat[0][3] * c3) * inv_det,
            (mat[3][1] * s5 - mat[3][2] * s4 + mat[3][3] * s3) * inv_det,
            (mat[2][2] * s4 - mat[2][1] * s5 - mat[2][3] * s3) * inv_det
        ],
        [
            (mat[1][2] * c2 - mat[1][0] * c5 - mat[1][3] * c1) * inv_det,
            (mat[0][0] * c5 - mat[0][2] * c2 + mat[0][3] * c1) * inv_det,
            (mat[3][2] * s2 - mat[3][0] * s5 - mat[3][3] * s1) * inv_det,
            (mat[2][0] * s5 - mat[2][2] * s2 + mat[2][3] * s1) * inv_det
        ],
        [
            (mat[1][0] * c4 - mat[1][1] * c2 + mat[1][3] * c0) * inv_det,
            (mat[0][1] * c2 - mat[0][0] * c4 - mat[0][3] * c0) * inv_det,
            (mat[3][0] * s4 - mat[3][1] * s2 + mat[3][3] * s0) * inv_det,
            (mat[2][1] * s2 - mat[2][0] * s4 - mat[2][3] * s0) * inv_det
        ],
        [
            (mat[1][1] * c1 - mat[1][0] * c3 - mat[1][2] * c0) * inv_det,
            (mat[0][0] * c3 - mat[0][1] * c1 + mat[0][2] * c0) * inv_det,
            (mat[3][1] * s1 - mat[3][0] * s3 - mat[3][2] * s0) * inv_det,
            (mat[2][0] * s3 - mat[2][1] * s1 + mat[2][2] * s0) * inv_det
        ]
    ]
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_row_mat2x3_mul() {
        let a: Matrix2x3<f64> = mat2x3_id();
        let b = a;
        let _ = row_mat2x3_mul(a, b);
    }

    #[test]
    fn test_row_mat3x4_mul() {
        let a: Matrix3x4<f64> = mat3x4_id();
        let b = a;
        let _ = row_mat3x4_mul(a, b);
    }

    fn ref_mat3_det(mat: Matrix3<i64>) -> i64 {
        mat[0][0] * mat[1][1] * mat[2][2]
            + mat[0][1] * mat[1][2] * mat[2][0]
            + mat[0][2] * mat[1][0] * mat[2][1]
            - mat[0][0] * mat[1][2] * mat[2][1]
            - mat[0][1] * mat[1][0] * mat[2][2]
            - mat[0][2] * mat[1][1] * mat[2][0]
    }

    fn ref_mat4_det(mat: Matrix4<i64>) -> i64 {
        mat[0][0] * mat[1][1] * mat[2][2] * mat[3][3]
            + mat[0][0] * mat[1][2] * mat[2][3] * mat[3][1]
            + mat[0][0] * mat[1][3] * mat[2][1] * mat[3][2]
            + mat[0][1] * mat[1][0] * mat[2][3] * mat[3][2]
            + mat[0][1] * mat[1][2] * mat[2][0] * mat[3][3]
            + mat[0][1] * mat[1][3] * mat[2][2] * mat[3][0]
            + mat[0][2] * mat[1][0] * mat[2][1] * mat[3][3]
            + mat[0][2] * mat[1][1] * mat[2][3] * mat[3][0]
            + mat[0][2] * mat[1][3] * mat[2][0] * mat[3][1]
            + mat[0][3] * mat[1][0] * mat[2][2] * mat[3][1]
            + mat[0][3] * mat[1][1] * mat[2][0] * mat[3][2]
            + mat[0][3] * mat[1][2] * mat[2][1] * mat[3][0]
            - mat[0][0] * mat[1][1] * mat[2][3] * mat[3][2]
            - mat[0][0] * mat[1][2] * mat[2][1] * mat[3][3]
            - mat[0][0] * mat[1][3] * mat[2][2] * mat[3][1]
            - mat[0][1] * mat[1][0] * mat[2][2] * mat[3][3]
            - mat[0][1] * mat[1][2] * mat[2][3] * mat[3][0]
            - mat[0][1] * mat[1][3] * mat[2][0] * mat[3][2]
            - mat[0][2] * mat[1][0] * mat[2][3] * mat[3][1]
            - mat[0][2] * mat[1][1] * mat[2][0] * mat[3][3]
            - mat[0][2] * mat[1][3] * mat[2][1] * mat[3][0]
            - mat[0][3] * mat[1][0] * mat[2][1] * mat[3][2]
            - mat[0][3] * mat[1][1] * mat[2][2] * mat[3][0]
            - mat[0][3] * mat[1][2] * mat[2][0] * mat[3][1]
    }

    #[test]
    fn test_det_exact_integer_parity() {
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut next = || -> i64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 56) as i64) - 128
        };
        for _ in 0..256 {
            let m3 = [
                [next(), next(), next()],
                [next(), next(), next()],
                [next(), next(), next()],
            ];
            assert_eq!(mat3_det(m3), ref_mat3_det(m3));

            let m34 = [
                [m3[0][0], m3[0][1], m3[0][2], next()],
                [m3[1][0], m3[1][1], m3[1][2], next()],
                [m3[2][0], m3[2][1], m3[2][2], next()],
            ];
            assert_eq!(mat3x4_det(m34), ref_mat3_det(m3));
            assert_eq!(mat4x3_det(mat3x4_transposed(m34)), ref_mat3_det(m3));

            let m4 = [
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
            ];
            assert_eq!(mat4_det(m4), ref_mat4_det(m4));
        }
    }

    #[test]
    fn test_inv_roundtrip_f64() {
        let mut s: u64 = 0xfedc_ba98_7654_3210;
        let mut next = || -> f64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            u * 2.0 - 1.0
        };
        for _ in 0..128 {
            let mut m4 = [
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
                [next(), next(), next(), next()],
            ];
            for i in 0..4 {
                m4[i][i] += 3.0;
            }
            let inv4 = mat4_inv(m4);
            let prod4 = row_mat4_mul(m4, inv4);
            let id4: Matrix4<f64> = mat4_id();
            for r in 0..4 {
                for c in 0..4 {
                    assert!((prod4[r][c] - id4[r][c]).abs() < 1e-12);
                }
            }

            let m3 = [
                [m4[0][0], m4[0][1], m4[0][2]],
                [m4[1][0], m4[1][1], m4[1][2]],
                [m4[2][0], m4[2][1], m4[2][2]],
            ];
            let inv3 = mat3_inv(m3);
            let prod3 = row_mat3_mul(m3, inv3);
            let id3: Matrix3<f64> = mat3_id();
            for r in 0..3 {
                for c in 0..3 {
                    assert!((prod3[r][c] - id3[r][c]).abs() < 1e-12);
                }
            }

            let m34 = [m4[0], m4[1], m4[2]];
            let inv34 = mat3x4_inv(m34);
            let prod34 = row_mat3x4_mul(m34, inv34);
            let id34: Matrix3x4<f64> = mat3x4_id();
            for r in 0..3 {
                for c in 0..4 {
                    assert!((prod34[r][c] - id34[r][c]).abs() < 1e-12);
                }
            }

            let m43 = mat3x4_transposed(m34);
            let inv43 = mat4x3_inv(m43);
            let inv34_t = mat3x4_transposed(inv34);
            for r in 0..4 {
                for c in 0..3 {
                    assert!((inv43[r][c] - inv34_t[r][c]).abs() < 1e-12);
                }
            }
            let p = [next(), next(), next()];
            let rt = col_mat4x3_transform_pos3(m43, col_mat4x3_transform_pos3(inv43, p));
            for c in 0..3 {
                assert!((rt[c] - p[c]).abs() < 1e-12);
            }
        }
    }
}
