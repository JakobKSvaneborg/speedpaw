// Does the actual init of GPAW module. Also needs to do Numpy array import,
// see https://numpy.org/doc/stable/reference/c-api/array.html#including-and-importing-the-c-api

#define __GPAW_SHOULD_IMPORT_NUMPY

#include "python_utils.h"
#include "extensions.h"
#include "_gpaw.h"

PyMODINIT_FUNC PyInit__gpaw(void)
{
    import_array1(0);
    PyObject* m = moduleinit();
    if (m == NULL)
        return NULL;
    if (!bind_paw_xc_extras(m))
    {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
