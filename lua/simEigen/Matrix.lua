local simEigen = loadPlugin 'simEigen';

local function logDeprecated(what, repl)
    local sim = require('sim-2')
    sim.addLog(sim.verbosity_warnings | sim.verbosity_once, what .. ' is deprecated. use ' .. repl .. ' instead')
end

local class = require 'middleclass'

local Matrix = class 'sim.Matrix'

-- limits for displaying a matrix data:
Matrix.static.maxDisplayRows = 40
Matrix.static.maxDisplayCols = 20

-- repeat relevant enums for convenience with star imports
Matrix.static.dataOrder = simEigen.dataOrder

local function isLargeForDisplay(m, opts)
    opts = opts or {}
    local rows, cols = simEigen.mtxGetSize(m.__handle)
    local maxDisplayRows = opts.maxDisplayRows or Matrix.static.maxDisplayRows or -1
    local maxDisplayCols = opts.maxDisplayCols or Matrix.static.maxDisplayCols or -1
    return (maxDisplayRows >= 0 and rows > maxDisplayRows) or (maxDisplayCols >= 0 and cols > maxDisplayCols)
end

-- @fun {lua_only=true} Matrix construct a new matrix; can also use the form: Matrix{{1, 2}, {3, 4}} to construct directly from data, size will be determined automatically
-- @arg int rows number of rows
-- @arg int cols number of columns
-- @arg table.float data initialization data (optional; can also be a single value)
-- @arg int order data order: simEigen.dataOrder.rowMajor (default) or simEigen.dataOrder.columnMajor
-- @ret table m the new matrix (Matrix)
function Matrix:initialize(rows, cols, data, order)
    -- construct from handle:
    if type(rows) == 'string' and cols == nil and data == nil then
        self.__handle = rows
        return
    end

    -- construct from 2D table data:
    if type(rows) == 'table' and cols == nil and data == nil then
        assert(#rows > 0, 'invalid table data')
        assert(type(rows[1]) == 'table', 'invalid table data')
        data = rows
        rows, cols = #data, #data[1]
        for _, row in ipairs(data) do
            assert(type(row) == 'table', 'invalid table data')
            assert(#row == cols, 'invalid table data')
        end
        data = reduce(table.add, data, {})
    end

    assert(math.type(rows) == 'integer', 'rows must be an integer')
    assert(math.type(cols) == 'integer', 'cols must be an integer')
    if data == nil or type(data) == 'number' then
        assert(rows >= 0, 'rows must be non-negative')
        assert(cols >= 0, 'cols must be non-negative')
        self.__handle = simEigen.mtxNewWithConstData(rows, cols, data or 0.)
    else
        assert(rows == -1 or rows >= 0, 'rows must be non-negative, or -1')
        assert(cols == -1 or cols >= 0, 'cols must be non-negative, or -1')
        assert(not (rows == -1 and cols == -1), 'rows and cols cannot be both -1')
        assert(type(data) == 'table', 'data must be a table')
        if rows == -1 then
            rows = #data // cols
        elseif cols == -1 then
            cols = #data // rows
        end
        assert(#data == rows * cols, 'invalid number of elements')
        self.__handle = simEigen.mtxNew(rows, cols, data, order or simEigen.dataOrder.rowMajor)
    end
end

-- @fun {lua_only=true} Matrix:abs compute element-wise absolute value
-- @ret table m a new matrix with result (Matrix)
function Matrix:abs()
    return self:op(simEigen.op.abs, nil, false)
end

-- @fun {lua_only=true} Matrix:acos compute element-wise arccosine
-- @ret table m a new matrix with result (Matrix)
function Matrix:acos()
    return self:op(simEigen.op.acos, nil, false)
end

-- @fun {lua_only=true} Matrix:add compute element-wise addition with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:add(m)
    return self:op(simEigen.op.add, m, false)
end

-- @fun {lua_only=true} Matrix:asin compute element-wise arcsine
-- @ret table m a new matrix with result (Matrix)
function Matrix:asin()
    return self:op(simEigen.op.asin, nil, false)
end

-- @fun {lua_only=true} Matrix:atan compute element-wise arctangent
-- @ret table m a new matrix with result (Matrix)
function Matrix:atan()
    return self:op(simEigen.op.atan, nil, false)
end

-- @fun {lua_only=true} Matrix:block return a block of this matrix
-- @arg int i start row
-- @arg int j start column
-- @arg int p block rows
-- @arg int q block columns
-- @ret table m a new matrix with result (Matrix)
function Matrix:block(i, j, p, q)
    i = i or 1
    j = j or 1
    p = p or -1
    q = q or -1
    assert(math.type(i) == 'integer', 'indices must be integer')
    assert(math.type(j) == 'integer', 'indices must be integer')
    assert(math.type(p) == 'integer', 'block sizes must be integer')
    assert(math.type(q) == 'integer', 'block sizes must be integer')
    local m = simEigen.mtxBlock(self.__handle, i - 1, j - 1, p, q)
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:blockassign assign a matrix to a block of this matrix
-- @arg table m the other matrix (Matrix)
-- @arg int i start row
-- @arg int j start column
-- @arg int p block rows
-- @arg int q block columns
-- @ret table self this matrix (Matrix)
function Matrix:blockassign(m, i, j, p, q)
    assert(not self.__readOnly, 'read-only Matrix')
    m = Matrix:tomatrix(m)
    i = i or 1
    j = j or 1
    p = p or -1
    q = q or -1
    assert(math.type(i) == 'integer', 'indices must be integer')
    assert(math.type(j) == 'integer', 'indices must be integer')
    assert(math.type(p) == 'integer', 'block sizes must be integer')
    assert(math.type(q) == 'integer', 'block sizes must be integer')
    simEigen.mtxBlockAssign(self.__handle, m.__handle, i - 1, j - 1, p, q)
    return self
end

-- @fun {lua_only=true} Matrix:ceil compute element-wise ceiling
-- @ret table m a new matrix with result (Matrix)
function Matrix:ceil()
    return self:op(simEigen.op.ceil, nil, false)
end

-- @fun {lua_only=true} Matrix:col return the j-th column as a new vector
-- @arg int j column index
-- @ret table m a new matrix with result (Matrix)
function Matrix:col(j)
    return self:block(1, j, -1, 1)
end

-- @fun {lua_only=true} Matrix:coldata get the data of the j-th column
-- @arg int j column index
-- @ret table.float a table of numbers
function Matrix:coldata(j)
    assert(math.type(j) == 'integer', 'indices must be integer')
    return simEigen.mtxGetColData(self.__handle, j - 1)
end

-- @fun {lua_only=true} Matrix:cols return the number of columns
-- @ret int number of columns
function Matrix:cols()
    local rows, cols = simEigen.mtxGetSize(self.__handle)
    return cols
end

-- @fun {lua_only=true} Matrix:copy create a copy of this matrix
-- @ret table m a new matrix with same dimensions and data (Matrix)
function Matrix:copy()
    local m = simEigen.mtxCopy(self.__handle)
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:cos compute element-wise cosine
-- @ret table m a new matrix with result (Matrix)
function Matrix:cos()
    return self:op(simEigen.op.cos, nil, false)
end

-- @fun {lua_only=true} Matrix:count return the number of data items
-- @ret int number of data items
function Matrix:count()
    local rows, cols = simEigen.mtxGetSize(self.__handle)
    return rows * cols
end

-- @fun {lua_only=true} Matrix:cross compute the vector cross product with 'v2'
-- @arg table v2 the other vector (Matrix)
-- @ret table v the resulting vector (Matrix)
function Matrix:cross(m)
    m = Matrix:tomatrix(m)
    assert(Matrix:isvector(self, 3) and Matrix:isvector(m, 3), 'arguments must be 3D vectors')
    local r = simEigen.mtxCross(self.__handle, m.__handle)
    r = Matrix(r)
    return r
end

-- @fun {lua_only=true} Matrix:data get the data of this matrix, in row-major order
-- @arg int order data order: simEigen.dataOrder.rowMajor (default) or simEigen.dataOrder.columnMajor
-- @ret table.float a table of numbers
function Matrix:data(order)
    return simEigen.mtxGetData(self.__handle, order or simEigen.dataOrder.rowMajor)
end

-- @fun {lua_only=true} Matrix:deg compute element-wise radians to degree conversion
-- @ret table m a new matrix with result (Matrix)
function Matrix:deg()
    return self:op(simEigen.op.deg, nil, false)
end

-- @fun {lua_only=true} Matrix:det compute matrix determinant
-- @ret double d matrix determinant
function Matrix:det()
    return simEigen.mtxDeterminant(self.__handle)
end

-- @fun {lua_only=true} Matrix:div compute element-wise division with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:div(m)
    return self:op(simEigen.op.div, m, false)
end

-- @fun {lua_only=true} Matrix:dot compute the dot product with 'v2'
-- @arg table v2 the other vector (Matrix)
-- @ret float the result
function Matrix:dot(m)
    m = Matrix:tomatrix(m)
    assert(Matrix:isvector(self) and Matrix:isvector(m, self:rows()), 'arguments must be vectors of same length')
    return simEigen.mtxDot(self.__handle, m.__handle)
end

-- @fun {lua_only=true} Matrix:exp compute element-wise exponential
-- @ret table m a new matrix with result (Matrix)
function Matrix:exp()
    return self:op(simEigen.op.exp, nil, false)
end

-- @fun {lua_only=true} Matrix:eye (class method) create a new identity matrix of given size
-- @arg int n size
-- @ret table m a new matrix with result (Matrix)
function Matrix:eye(size)
    assert(self == Matrix, 'class method')
    assert(math.type(size) == 'integer', 'argument must be integer')
    local data = {}
    for i = 1, size do for j = 1, size do table.insert(data, i == j and 1 or 0) end end
    return Matrix(size, size, data)
end

-- @fun {lua_only=true} Matrix:floor compute element-wise floor
-- @ret table m a new matrix with result (Matrix)
function Matrix:floor()
    return self:op(simEigen.op.floor, nil, false)
end

-- @fun {lua_only=true} Matrix:freeze flag this matrix as read-only
-- @ret table m the original matrix (Matrix)
function Matrix:freeze()
    self.__readOnly = true
    return self
end

function Matrix:fromtable(t)
    assert(self == Matrix, 'class method')
    assert(type(t) == 'table', 'bad type')
    if t.dims ~= nil and t.data ~= nil then
        assert(#t.dims == 2, 'only 2d grids are supported by this class')
        return Matrix(t.dims[1], t.dims[2], t.data)
    elseif type(t[1]) == 'table' then
        return Matrix(t)
    elseif type(t[1]) == 'number' then
        return Matrix(-1, 1, t)
    end
    error 'bad table'
end

function Matrix:get(i, j)
    logDeprecated('m:get(i, j)', 'm:item(i, j)')
    return self:item(i, g)
end

-- @fun {lua_only=true} Matrix:horzcat stack two or more matrices horizontally
-- @arg table m2 matrix to stack (Matrix)
-- @ret table m a new matrix with result (Matrix)
function Matrix:horzcat(...)
    local ms = {...}
    if not Matrix:ismatrix(self) and #ms == 1 and type(ms[1]) == 'table' and not getmetatable(ms[1]) then ms = ms[1] end
    if Matrix:ismatrix(self) then table.insert(ms, 1, self) end
    for i = 1, #ms do ms[i] = Matrix:tomatrix(ms[i]) end
    local m = simEigen.mtxHorzCat(map(function(m) return m.__handle end, ms))
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:iabs compute element-wise absolute value, in place
-- @ret table self this matrix (Matrix)
function Matrix:iabs()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.abs, nil, true)
end

-- @fun {lua_only=true} Matrix:iacos compute element-wise arccosine, in place
-- @ret table self this matrix (Matrix)
function Matrix:iacos()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.acos, nil, true)
end

-- @fun {lua_only=true} Matrix:iadd compute element-wise addition with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:iadd(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.add, m, true)
end

-- @fun {lua_only=true} Matrix:iasin compute element-wise arcsine, in place
-- @ret table self this matrix (Matrix)
function Matrix:iasin()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.asin, nil, true)
end

-- @fun {lua_only=true} Matrix:iatan compute element-wise arctangent, in place
-- @ret table self this matrix (Matrix)
function Matrix:iatan()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.atan, nil, true)
end

-- @fun {lua_only=true} Matrix:iceil compute element-wise ceiling, in place
-- @ret table self this matrix (Matrix)
function Matrix:iceil()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.ceil, nil, true)
end

-- @fun {lua_only=true} Matrix:icos compute element-wise cosine, in place
-- @ret table self this matrix (Matrix)
function Matrix:icos()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.cos, nil, true)
end

-- @fun {lua_only=true} Matrix:ideg compute element-wise radians to degrees conversion, in place
-- @ret table self this matrix (Matrix)
function Matrix:ideg()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.deg, nil, true)
end

-- @fun {lua_only=true} Matrix:idiv compute element-wise division with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:idiv(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.div, m, true)
end

-- @fun {lua_only=true} Matrix:iexp compute element-wise exponential, in place
-- @ret table self this matrix (Matrix)
function Matrix:iexp()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.exp, nil, true)
end

-- @fun {lua_only=true} Matrix:ifloor compute element-wise floor, in place
-- @ret table self this matrix (Matrix)
function Matrix:ifloor()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.floor, nil, true)
end

-- @fun {lua_only=true} Matrix:iintdiv compute element-wise integer division with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:iintdiv(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.intdiv, m, true)
end

-- @fun {lua_only=true} Matrix:ilog compute element-wise natural logarithm, in place
-- @ret table self this matrix (Matrix)
function Matrix:ilog()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.log, nil, true)
end

-- @fun {lua_only=true} Matrix:ilog2 compute element-wise base-2 logarithm, in place
-- @ret table self this matrix (Matrix)
function Matrix:ilog2()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.log2, nil, true)
end

-- @fun {lua_only=true} Matrix:ilog10 compute element-wise base-10 logarithm, in place
-- @ret table self this matrix (Matrix)
function Matrix:ilog10()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.log10, nil, true)
end

-- @fun {lua_only=true} Matrix:imax compute element-wise maximum with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:imax(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.max, m, true)
end

-- @fun {lua_only=true} Matrix:imin compute element-wise minimum with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:imin(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.min, m, true)
end

-- @fun {lua_only=true} Matrix:imod compute element-wise modulo with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:imod(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.mod, m, true)
end

-- @fun {lua_only=true} Matrix:imul compute matrix multiplication with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:imul(m)
    assert(not self.__readOnly, 'read-only Matrix')
    if type(m) == 'number' then
        return self:op(simEigen.op.times, m, true)
    end
    m = Matrix:tomatrix(m)
    simEigen.mtxIMul(self.__handle, m.__handle)
    return self
end

-- @fun {lua_only=true} Matrix:intdiv compute element-wise integer division with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:intdiv(m)
    return self:op(simEigen.op.intdiv, m, false)
end

-- @fun {lua_only=true} Matrix:inversetransform compute the inverse of a 4×4 transform matrix, returns a new matrix
-- @ret table m a new matrix with result (Matrix)
function Matrix:inversetransform()
    assert(self:ismatrix(4, 4), 'only works on 4x4 transform matrices')
    local R, t = self:block(1, 1, 3, 3), self:block(1, 4, 3, 1)
    return R:t():horzcat(-R:t() * t):vertcat(Matrix(1, 4, {0, 0, 0, 1}))
end

-- @fun {lua_only=true} Matrix:irad compute element-wise degrees to radians conversion, in place
-- @ret table self this matrix (Matrix)
function Matrix:irad()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.rad, nil, true)
end

-- @fun {lua_only=true} Matrix:isin compute element-wise sine, in place
-- @ret table self this matrix (Matrix)
function Matrix:isin()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.sin, nil, true)
end

-- @fun {lua_only=true} Matrix:ismatrix (class method) check wether the argument is a Matrix
-- @arg any m
-- @ret bool true if the argument is an instance of Matrix
function Matrix:ismatrix(m, rowCount, colCount)
    if rawequal(self, Matrix) then
        -- used as a class method:
        if not Matrix.isInstanceOf(m, Matrix) then return false end
        if rowCount ~= nil then
            assert(math.type(rowCount) == 'integer', 'row count must be integer')
            if m:rows() ~= rowCount then return false end
        end
        if colCount ~= nil then
            assert(math.type(colCount) == 'integer', 'col count must be integer')
            if m:cols() ~= colCount then return false end
        end
        return true
    elseif Matrix.isInstanceOf(self, Matrix) then
        -- used as object method:
        assert(colCount == nil, 'too many args')
        return Matrix:ismatrix(self, m, rowCount)
    else
        return false
    end
end

-- @fun {lua_only=true} Matrix:isorthogonal check wether the matrix is orthogonal
-- @arg {type='double',default='1e-6'} tol tolerance
-- @ret bool true if the matrix is orthogonal
function Matrix:isorthogonal(tol)
    tol = tol or 1e-6
    local z = self:t() * self - Matrix:eye(self:rows())
    return all(function(x) return math.abs(x) < tol end, z:data())
end

-- @fun {lua_only=true} Matrix:isqrt compute element-wise square root, in place
-- @ret table self this matrix (Matrix)
function Matrix:isqrt()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.sqrt, nil, true)
end

-- @fun {lua_only=true} Matrix:isub compute element-wise subtraction with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:isub(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.sub, m, true)
end

-- @fun {lua_only=true} Matrix:isvector (class method) check wether the argument is a N×1 Matrix
-- @arg any m
-- @ret bool true if the argument is an instance of Matrix of size N×1
function Matrix:isvector(m, elemCount)
    if rawequal(self, Matrix) then
        -- used as a class method:
        return Matrix:ismatrix(m, elemCount, 1)
    elseif Matrix:ismatrix(self) then
        -- used as object method:
        assert(elemCount == nil, 'too many arguments')
        m, elemCount = nil, m
        return self:ismatrix(elemCount, 1)
    else
        return false
    end
end

-- @fun {lua_only=true} Matrix:itan compute element-wise tangent, in place
-- @ret table self this matrix (Matrix)
function Matrix:itan()
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.tan, nil, true)
end

-- @fun {lua_only=true} Matrix:itimes compute element-wise multiplication with another matrix or scalar, in place
-- @arg table m the other matrix (Matrix) or a scalar (float)
-- @ret table self this matrix (Matrix)
function Matrix:itimes(m)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:op(simEigen.op.times, m, true)
end

-- @fun {lua_only=true} Matrix:item return the item at position (i, j)
-- @arg int i row index
-- @arg int j column index
-- @ret float value
function Matrix:item(i, j)
    assert(math.type(i) == 'integer')
    assert(math.type(j) == 'integer')
    return simEigen.mtxGetItem(self.__handle, i - 1, j - 1)
end

-- @fun {lua_only=true} Matrix:kron compute kronecker product with another matrix
-- @arg table m2 the other matrix (Matrix)
-- @ret table m a new matrix with result (Matrix)
function Matrix:kron(m)
    m = Matrix:tomatrix(m)
    local r = simEigen.mtxKron(self.__handle, m.__handle)
    r = Matrix(r)
    return r
end

-- @fun {lua_only=true} Matrix:linspace (class method) create a new matrix of 'count' evenly spaced elements from 'low' to 'high'
-- @arg float low lower bound
-- @arg float high upper bound
-- @arg int count number of elements
-- @ret table m a new matrix (Matrix)
function Matrix:linspace(low, high, count)
    assert(self == Matrix, 'class method')
    if math.type(low) == 'integer' and high == nil and count == nil then
        low, high, count = 1, low, low
    end
    assert(math.type(count) == 'integer' and count > 1, 'invalid count')
    local m = simEigen.mtxLinSpaced(count, low, high)
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:log compute element-wise natural logarithm
-- @ret table m a new matrix with result (Matrix)
function Matrix:log()
    return self:op(simEigen.op.log, nil, false)
end

-- @fun {lua_only=true} Matrix:log2 compute element-wise base-2 logarithm
-- @ret table m a new matrix with result (Matrix)
function Matrix:log2()
    return self:op(simEigen.op.log2, nil, false)
end

-- @fun {lua_only=true} Matrix:log10 compute element-wise base-10 logarithm
-- @ret table m a new matrix with result (Matrix)
function Matrix:log10()
    return self:op(simEigen.op.log10, nil, false)
end

-- @fun {lua_only=true} Matrix:max compute element-wise maximum with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:max(m)
    return self:op(simEigen.op.max, m, false)
end

-- @fun {lua_only=true} Matrix:maxcoeff compute the maximum value amongst all elements
-- @ret float result
function Matrix:maxcoeff()
    return simEigen.mtxMaxCoeff(self.__handle)
end

-- @fun {lua_only=true} Matrix:maxcoeff compute the mean value amongst all elements
-- @ret float result
function Matrix:mean()
    return simEigen.mtxMean(self.__handle)
end

-- @fun {lua_only=true} Matrix:min compute element-wise minimum with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:min(m)
    return self:op(simEigen.op.min, m, false)
end

-- @fun {lua_only=true} Matrix:maxcoeff compute the minimum value amongst all elements
-- @ret float result
function Matrix:mincoeff()
    return simEigen.mtxMinCoeff(self.__handle)
end

-- @fun {lua_only=true} Matrix:mod compute element-wise modulo with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:mod(m)
    return self:op(simEigen.op.mod, m, false)
end

-- @fun {lua_only=true} Matrix:mul compute multiplication with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:mul(m)
    if type(m) == 'number' then
        return self:op(simEigen.op.times, m, false)
    end
    m = Matrix:tomatrix(m, self:cols())
    local r = simEigen.mtxMul(self.__handle, m.__handle)
    r = Matrix(r)
    return r
end

-- @fun {lua_only=true} Matrix:norm compute the euclidean norm
-- @ret float result
function Matrix:norm()
    return simEigen.mtxNorm(self.__handle)
end

-- @fun {lua_only=true} Matrix:normalize normalize the value of elements, in place
-- @ret table self this matrix (Matrix)
function Matrix:normalize()
    assert(not self.__readOnly, 'read-only Matrix')
    simEigen.mtxNormalize(self.__handle)
    return self
end

-- @fun {lua_only=true} Matrix:normalized return a new matrix with element values normalized
-- @ret table m a new matrix with result (Matrix)
function Matrix:normalized()
    local m = simEigen.mtxNormalized(self.__handle)
    m = Matrix(m)
    return m
end

function Matrix:op(op, x, inplace)
    assert(not inplace or not self.__readOnly, 'read-only Matrix')
    local r
    if type(x) == 'number' then
        r = simEigen.mtxOpK(self.__handle, op, x, inplace)
    else
        if x then x = Matrix:tomatrix(x, self:rows(), self:cols()) end
        r = simEigen.mtxOp(self.__handle, op, (x or {}).__handle, inplace)
    end
    r = inplace and self or Matrix(r)
    return r
end

-- @fun {lua_only=true} Matrix:pinv compute the pseudo inverse of this matrix, and if 'b' is passed, return also the 'x' solution to m*x=b
-- @arg table b optional vector to solve for m*x=b
-- @arg float damping
-- @ret table m a new matrix with result (Matrix)
-- @ret table the solution to m*x=b, if b was passed (Matrix)
function Matrix:pinv(b, damping)
    if b then b = Matrix:tomatrix(b) end
    assert(damping == nil or type(damping) == 'number', 'damping must be numeric')
    damping = damping or 0.0
    local m, x = simEigen.mtxPInv(self.__handle, (b or {}).__handle)
    m = Matrix(m)
    if x then
        x = Matrix(x)
        return m, x
    else
        return m
    end
end

-- @fun {lua_only=true} Matrix:print print the contents of this matrix
function Matrix:print(opts)
    opts = table.update({}, opts or {}, {
        maxDisplayRows = -1,
        maxDisplayCols = -1,
    })
    print(self:__todisplay(opts))
end

-- @fun {lua_only=true} Matrix:prod compute the product of all elements of this matrix
-- @ret float product
function Matrix:prod()
    return simEigen.mtxProd(self.__handle)
end

-- @fun {lua_only=true} Matrix:random (class method) return a matrix of uniformly distributed random values in the given range
-- @arg int rows new row count
-- @arg int cols new column count
-- @arg table.float range {minValue, maxValue}, defaults to {-1, 1}
-- @ret table m a new matrix of random values in the given range (Matrix)
function Matrix:random(rows, cols, range)
    assert(self == Matrix, 'class method')
    local m = simEigen.mtxRandom(rows, cols)
    m = Matrix(m)
    if range then
        assert(type(range) == 'table' and #range == 2 and type(range[1]) == 'number' and type(range[2]) == 'number', 'invalid range')
        local k = 0.5 * (range[2] - range[1])
        m:imul(k)
        m:iadd(range[1] + k)
    end
    return m
end

-- @fun {lua_only=true} Matrix:rad compute element-wise degrees to radians conversion
-- @ret table m a new matrix with result (Matrix)
function Matrix:rad()
    return self:op(simEigen.op.rad, nil, false)
end

-- @fun {lua_only=true} Matrix:reshaped return a reshaped version of this matrix
-- @arg int rows new row count
-- @arg int cols new column count
-- @ret table m a new matrix with result (Matrix)
function Matrix:reshaped(rows, cols)
    assert(math.type(rows) == 'integer', 'row count must be integer')
    assert(math.type(cols) == 'integer', 'col count must be integer')
    local m = simEigen.mtxReshaped(self.__handle, rows, cols)
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:row return the i-th row as a new vector
-- @arg int i row index
-- @ret table m a new matrix with result (Matrix)
function Matrix:row(i)
    return self:block(i, 1, 1, -1)
end

-- @fun {lua_only=true} Matrix:rowdata get the data of the i-th row
-- @arg int i row index
-- @ret table.float a table of numbers
function Matrix:rowdata(i)
    assert(math.type(i) == 'integer', 'indices must be integer')
    return simEigen.mtxGetRowData(self.__handle, i - 1)
end

-- @fun {lua_only=true} Matrix:rows return the number of rows
-- @ret int number of rows
function Matrix:rows()
    local rows, cols = simEigen.mtxGetSize(self.__handle)
    return rows
end

function Matrix:set(i, j, data)
    assert(not self.__readOnly, 'read-only Matrix')
    logDeprecated('m:set(i, j, val)', 'm:setitem(i, j, val)')
    return self:setitem(i, j, data)
end

-- @fun {lua_only=true} Matrix:setcol assign a vector to the j-th column
-- @arg int j column index
-- @arg table col a column vector
-- @ret table self this matrix (Matrix)
function Matrix:setcol(j, col)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:blockassign(col, 1, j, -1, 1)
end

-- @fun {lua_only=true} Matrix:setcoldata assign data to the j-th column
-- @arg int j column index
-- @arg table.float data column data
-- @ret table self this matrix (Matrix)
function Matrix:setcoldata(j, data)
    assert(not self.__readOnly, 'read-only Matrix')
    assert(math.type(j) == 'integer', 'indices must be integer')
    simEigen.mtxSetColData(self.__handle, j - 1, data)
    return self
end

-- @fun {lua_only=true} Matrix:setdata assign data to the matrix, in row-major order
-- @arg table.float data matrix data
-- @arg int order data order: simEigen.dataOrder.rowMajor (default) or simEigen.dataOrder.columnMajor
-- @ret table self this matrix (Matrix)
function Matrix:setdata(data, order)
    assert(not self.__readOnly, 'read-only Matrix')
    assert(type(data) == 'table')
    simEigen.mtxSetData(self.__handle, data, order or simEigen.dataOrder.rowMajor)
    return self
end

-- @fun {lua_only=true} Matrix:setitem change one element in the matrix
-- @arg int i row index
-- @arg int j column index
-- @arg table.float data element value
-- @ret table self this matrix (Matrix)
function Matrix:setitem(i, j, data)
    assert(not self.__readOnly, 'read-only Matrix')
    assert(math.type(i) == 'integer', 'indices must be integer')
    assert(math.type(j) == 'integer', 'indices must be integer')
    simEigen.mtxSetItem(self.__handle, i - 1, j - 1, data)
    return self
end

-- @fun {lua_only=true} Matrix:setrow assign a vector to the i-th row
-- @arg int i row index
-- @arg table row a row vector
-- @ret table m a new matrix with result (Matrix)
function Matrix:setrow(i, row)
    assert(not self.__readOnly, 'read-only Matrix')
    return self:blockassign(row, i, 1, 1, -1)
end

-- @fun {lua_only=true} Matrix:setrowdata assign data to the i-th row
-- @arg int i row index
-- @arg table.float data row data
-- @ret table self this matrix (Matrix)
function Matrix:setrowdata(i, data)
    assert(not self.__readOnly, 'read-only Matrix')
    assert(math.type(i) == 'integer', 'indices must be integer')
    simEigen.mtxSetRowData(self.__handle, i - 1, data)
    return self
end

-- @fun {lua_only=true} Matrix:sin compute element-wise sine
-- @ret table m a new matrix with result (Matrix)
function Matrix:sin()
    return self:op(simEigen.op.sin, nil, false)
end

-- @fun {lua_only=true} Matrix:sqrt compute element-wise square root
-- @ret table m a new matrix with result (Matrix)
function Matrix:sqrt()
    return self:op(simEigen.op.sqrt, nil, false)
end

-- @fun {lua_only=true} Matrix:norm compute the squared euclidean norm
-- @ret float result
function Matrix:squarednorm()
    return simEigen.mtxSquaredNorm(self.__handle)
end

-- @fun {lua_only=true} Matrix:sub compute element-wise subtraction with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:sub(m)
    return self:op(simEigen.op.sub, m, false)
end

-- @fun {lua_only=true} Matrix:prod compute the sum of all elements of this matrix
-- @ret float sum
function Matrix:sum()
    return simEigen.mtxSum(self.__handle)
end

-- @fun {lua_only=true} Matrix:svd compute the singular value decomposition
-- @arg {type='bool',default=false} computeThinU
-- @arg {type='bool',default=false} computeThinV
-- @arg {type='table',nullable=true,default_nil=true} b 'b' vector, optional (Matrix)
-- @ret table s (Matrix)
-- @ret table u (Matrix)
-- @ret table v (Matrix)
-- @ret table x (Matrix)
function Matrix:svd(computeThinU, computeThinV, b)
    assert(computeThinU == nil or type(computeThinU) == 'boolean', 'computeThinU must be bool')
    assert(computeThinV == nil or type(computeThinV) == 'boolean', 'computeThinV must be bool')
    computeThinU = computeThinU == true
    computeThinV = computeThinV == true
    if b then b = Matrix:tomatrix(b) end
    local s, u, v, x = simEigen.mtxSVD(self.__handle, computeThinU, computeThinV, (b or {}).__handle)
    s = Matrix(s)
    u = Matrix(u)
    v = Matrix(v)
    if x then
        x = Matrix(x)
        return s, u, v, x
    else
        return s, u, v
    end
end

function Matrix:t()
    return self:transposed()
end

-- @fun {lua_only=true} Matrix:tan compute element-wise tangent
-- @ret table m a new matrix with result (Matrix)
function Matrix:tan()
    return self:op(simEigen.op.tan, nil, false)
end

-- @fun {lua_only=true} Matrix:times compute element-wise multiplication with another matrix or scalar
-- @arg table m2 the other matrix (Matrix) or a scalar (float)
-- @ret table m a new matrix with result (Matrix)
function Matrix:times(m)
    return self:op(simEigen.op.times, m, false)
end

-- @fun {lua_only=true} Matrix:togrid convert this matrix to the 'grid' interchange format
-- @ret table g the matrix represented as a grid, e.g. {dims = {rows, cols}, data = <row-major data>}
function Matrix:togrid(format)
    return {dims = {self:rows(), self:cols()}, data = self:data()}
end

-- @fun {lua_only=true} Matrix:tomatrix make sure the argument is a matrix, converting it if necessary
-- @ret table v either a plain table or a matrix
-- @ret int rows the required number of rows (can be -1 if cols is not -1, in which case it will automatically be determined)
-- @ret int cols the required number of columns (can be -1 if rows is not -1, in which case it will automatically be determined)
-- @ret table q the matrix (Matrix)
function Matrix:tomatrix(v, rows, cols)
    assert(self == Matrix, 'class method')
    rows = rows or -1
    cols = cols or -1
    local expshape = (rows == -1 and 'M' or rows) .. 'x' .. (cols == -1 and 'N' or cols)
    if Matrix:ismatrix(v) then
        assert(rows == -1 or rows == v:rows(), 'must be ' .. expshape)
        assert(cols == -1 or cols == v:cols(), 'must be ' .. expshape)
        return v
    end
    if type(v) == 'table' then
        local tv1 = type(v[1])
        if next(v) == nil or tv1 == 'number' then
            -- flat table data:
            return Matrix(rows, cols, v)
        elseif tv1 == 'table' and type(v[1][1]) == 'number' then
            -- 2D table data:
            local m = Matrix:fromtable(v)
            assert(rows == -1 or rows == m:rows(), 'must be ' .. expshape)
            assert(cols == -1 or cols == m:cols(), 'must be ' .. expshape)
            return m
        else
            error 'invalid args'
        end
    end
    error 'invalid data'
end

-- @fun {lua_only=true} Matrix:totable convert this matrix a nested (i.e. 2D) table
-- @ret table t the matrix represented as a 2D table
function Matrix:totable(order)
    order = order or simEigen.dataOrder.rowMajor
    local t = {}
    if order == simEigen.dataOrder.rowMajor then
        for i = 1, self:rows() do
            table.insert(t, self:rowdata(i))
        end
    elseif order == simEigen.dataOrder.columnMajor then
        for j = 1, self:cols() do
            table.insert(t, self:coldata(j))
        end
    else
        error 'unsupported format'
    end
    return t
end

-- @fun {lua_only=true} Matrix:trace compute the matrix trace
-- @ret float trace
function Matrix:trace()
    return simEigen.mtxTrace(self.__handle)
end

-- @fun {lua_only=true} Matrix:transform transform a 3D vector using this 4×4 transform matrix, returns a new vector
-- @arg table v a 3D vector (Matrix)
-- @ret table m a new vector with result (Matrix)
function Matrix:transform(v)
    assert(self:ismatrix(4, 4), 'only works on 4x4 transform matrices')
    v = Matrix:tovector(v, 3)
    local Rt, t = self:block(1, 1, 3, 3), self:block(1, 4, 3, 1)
    Rt.transpose()
    return Rt:horzcat(-Rt * t):vertcat(Matrix(1, 4, {0, 0, 0, 1}))
end

-- @fun {lua_only=true} Matrix:transpose transpose the matrix, in place
-- @ret table self this matrix (Matrix)
function Matrix:transpose()
    assert(not self.__readOnly, 'read-only Matrix')
    simEigen.mtxTranspose(self.__handle)
    return self
end

-- @fun {lua_only=true} Matrix:transposed return transposed matrix
-- @ret table m a new matrix transposed (Matrix)
function Matrix:transposed()
    local m = simEigen.mtxTransposed(self.__handle)
    m = Matrix(m)
    return m
end

-- @fun {lua_only=true} Matrix:vertcat stack two or more matrices vertically
-- @arg table m2 matrix to stack (Matrix)
-- @ret table m a new matrix with result (Matrix)
function Matrix:vertcat(...)
    local ms = {...}
    if not Matrix:ismatrix(self) and #ms == 1 and type(ms[1]) == 'table' and not getmetatable(ms[1]) then ms = ms[1] end
    if Matrix:ismatrix(self) then table.insert(ms, 1, self) end
    for i = 1, #ms do ms[i] = Matrix:tomatrix(ms[i]) end
    local m = simEigen.mtxVertCat(map(function(m) return m.__handle end, ms))
    m = Matrix(m)
    return m
end

function Matrix:__add(m)
    if type(self) == 'number' then self, m = m, self end
    return self:add(m)
end

function Matrix:__bor(m)
    local Quaternion = require 'simEigen.Quaternion'
    if Quaternion:isquaternion(m) then
        local Pose = require 'simEigen.Pose'
        return Pose(self, m)
    end
    m = Matrix:tomatrix(m)
    assert(self:rows() == m:rows(), 'row count mismatch')
    return Matrix:horzcat(self, m)
end

function Matrix:__concat(m)
    return self:dot(m)
end

function Matrix:__copy()
    return self:copy()
end

function Matrix:__deepcopy(m)
    return self:copy()
end

function Matrix:__div(k)
    return self:div(k)
end

function Matrix:__eq(m)
    if Matrix:ismatrix(m) then
        return self.__handle == m.__handle
    else
        return false
    end
end

function Matrix:__gc()
    simEigen.mtxDestroy(self.__handle)
end

--[[
if package.config:sub(1,1) == '\\' then
    -- TEMP fix for strange error on Windows related to garbage collection
    function Matrix:__gc()
        if __simEigenCont == nil then __simEigenCont = {} end
        if __simEigenCont2 == nil then __simEigenCont2 = {} end
        __simEigenCont[#__simEigenCont + 1] = self.__handle
        if #__simEigenCont > 10000 then
            __simEigenCont2[#__simEigenCont2 + 1] = __simEigenCont
            __simEigenCont = {}
        end
        while #__simEigenCont2 > 0 do
            for j = 1, #__simEigenCont2[1] do
                simEigen.mtxDestroy(__simEigenCont2[1][j])
            end
            table.remove(__simEigenCont2, 1)
        end
    end
end
--]]

function Matrix:__idiv(k)
    return self:intdiv(k)
end

function Matrix:__index(k)
    if math.type(k) == 'integer' then
        if self:rows() == 1 then
            return self:item(1, k)
        elseif self:cols() == 1 then
            return self:item(k, 1)
        elseif k >= 1 and k <= self:rows() then
            return setmetatable(
                {
                    __handle = self.__handle,
                    __row = k,
                    data = function(rowref)
                        return simEigen.mtxGetRowData(rowref.__handle, rowref.__row - 1)
                    end,
                },
                {
                    __index = function(t, j)
                        if math.type(j) == 'integer' then
                            return self:item(t.__row, j)
                        else
                            return rawget(t, j)
                        end
                    end,
                    __newindex = function(t, j, v)
                        if math.type(j) == 'integer' then
                            self:setitem(t.__row, j, v)
                        else
                            error 'bad type'
                        end
                    end,
                    __tostring = function(t)
                        return string.format('<reference to %s row %d>', t.__handle, t.__row)
                    end,
                }
            )
        end
    elseif k == 'T' then
        return self:transposed()
    else
        return rawget(self, k)
    end
end

function Matrix:__ismatrix()
    return Matrix:ismatrix(self)
end

function Matrix:__isvector3()
    return Matrix:ismatrix(self, 3, 1)
end

function Matrix:__len()
    if self:rows() == 1 then
        return self:cols()
    else
        return self:rows()
    end
end

function Matrix:__mod(k)
    return self:mod(k)
end

function Matrix:__mul(m)
    if type(self) == 'number' then self, m = m, self end
    return self:mul(m)
end

function Matrix:__newindex(k, v)
    if math.type(k) == 'integer' then
        if self:rows() == 1 then
            return self:setitem(1, k, v)
        elseif self:cols() == 1 then
            return self:setitem(k, 1, v)
        else
            return self:setrow(k, v)
        end
    else
        rawset(self, k, v)
    end
end

function Matrix:__pairs()
    -- for completion, return methods of Matrix
    return pairs(Matrix)
end

function Matrix:__pow(m)
    return self:cross(m)
end

function Matrix:__sub(m)
    if type(self) == 'number' then return m * (-1) + self end
    return self:sub(m)
end

function Matrix:__tocbor(sref, stref)
    local cbor = require 'sim.cbor'
    local cbor_c = require 'org.conman.cbor_c'
    local array = require 'array'
    return cbor_c.encode(0xC0, cbor.Tags.Array.Nd) -- RFC8746 multi-dimensional array tag
        .. cbor.TYPE.ARRAY(2)
            .. cbor.encode{self:rows(), self:cols()}
            .. cbor.encode(array(self:data()))
end

function Matrix:__todisplay(opts)
    opts = opts or {}
    local out = ''

    local rows, cols = simEigen.mtxGetSize(self.__handle)

    if rows == 0 or cols == 0 then
        return string.format('∅ [%dx%d]', rows, cols)
    end

    if isLargeForDisplay(self, opts) then
        return self:__tostring{noData = true}
    end

    opts.numToString = opts.numToString or string.numbertostring
    local s = {}
    local colwi, colwd = {}, {}
    for i = 1, rows do
        s[i] = self:rowdata(i)
        for j = 1, #s[i] do
            local ns = opts.numToString(s[i][j])
            local ns = string.split(ns .. '.', '%.')
            ns = {ns[1], ns[2]}
            if math.type(s[i][j]) == 'float' then ns[2] = '.' .. ns[2] end
            s[i][j] = ns
            colwi[j] = math.max(colwi[j] or 0, #s[i][j][1])
            colwd[j] = math.max(colwd[j] or 0, #s[i][j][2])
        end
    end

    parenthesesRenderStyles = parenthesesRenderStyles or {
        curly = {
            left  = {top = '\u{23A7}', mid = '\u{23A8}', btm = '\u{23A9}', single = '{'},
            right = {top = '\u{23AD}', mid = '\u{23AA}', btm = '\u{23AB}', single = '}'},
        },
        round = {
            left  = {top = '\u{239B}', mid = '\u{239C}', btm = '\u{239D}', single = '('},
            right = {top = '\u{239E}', mid = '\u{239F}', btm = '\u{23A0}', single = ')'},
        },
        square = {
            left  = {top = '\u{23A1}', mid = '\u{23A2}', btm = '\u{23A3}', single = '['},
            right = {top = '\u{23A4}', mid = '\u{23A5}', btm = '\u{23A6}', single = ']'},
        },
    }
    parenthesesRenderStyle = parenthesesRenderStyle or parenthesesRenderStyles.round

    for i = 1, rows do
        out = out .. (i > 1 and '\n' or '')
        local tmb
        if rows == 1 then
            tmb = 'single'
        elseif i == 1 then
            tmb = 'top'
        elseif i == rows then
            tmb = 'btm'
        else
            tmb = 'mid'
        end
        out = out .. parenthesesRenderStyle.left[tmb] .. ' '
        for j = 1, #s[i] do
            out = out .. (j > 1 and '  ' or '')
            out = out .. string.format('%' .. colwi[j] .. 's', s[i][j][1])
            out = out .. string.format('%-' .. colwd[j] .. 's', s[i][j][2])
        end
        out = out .. ' ' .. parenthesesRenderStyle.right[tmb]
    end

    return out
end

function Matrix:__tomatrix()
    return self:data()
end

function Matrix:__tostring(opts)
    opts = opts or {}

    local out = ''
    local rows, cols = simEigen.mtxGetSize(self.__handle)
    out = out .. self.class.name
    out = out .. '(' .. rows .. ', ' .. cols .. ', {'
    if opts.noData or isLargeForDisplay(self, opts) then
        out = out .. '...'
    else
        local data = self:data()
        for i = 0, rows - 1 do
            for j = 0, cols - 1 do
                out = out .. (i == 0 and j == 0 and '' or ', ') .. tostring(data[1 + cols * i + j])
            end
        end
    end
    out = out .. '})'
    return out
end

function Matrix:__tovector3()
    assert(Matrix:ismatrix(self, 3, 1), 'incorrect size for vector3')
    return self:data()
end

function Matrix:__unm()
    return self:op(simEigen.op.unm, nil, false)
end

return Matrix
