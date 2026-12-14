import math
import numpy as np
from scipy.special import legendre, hermitenorm
from pce.quad4pce import PceSmolyakGrid
import pce.util4pce as utl
from timeit import default_timer as timer
from joblib import Parallel, delayed
import warnings

# version of the file format used by PolyChaos.export_grid
GRID_FORMAT_VERSION = 1

class PolyChaos():
    """
    POLYCHAOS is a class that makes it possible to perform uncertainty quantification
    by means of the Polynomial Chaos Expansion method.

    AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
    DATE: 17.12.2018
    HISTORY:
    """

    def __repr__(self):
        return f"PolyChaos: dim={self.dim}, order={self.order}"
    

    def __str__(self):
        # aux variables
        kmax = 5
        msg = ""
        
        msg += "Polynomial Chaos Expansion\n"
        msg += "--------------------------\n"
        msg += f"    dimensions: {self.dim}\n"
        msg += f"    order: {self.order}\n"
        
        msg += "    distrib: ["
        for k, ele in enumerate(self.distrib):
            if k > kmax - 1:
                msg += ' ... '
                break
            elif k == len(self.distrib)  - 1:
                msg += ele.upper()
            else:
                msg += ele.upper() + " , "
        msg += "]\n"

        msg += "    param: ["
        for k, ele in enumerate(self.param):
            if k > kmax - 1:
                msg += ' ... '
                break
            elif k == len(self.param)  - 1:
                msg += str(ele)
            else:
                msg += str(ele) + " , "
        msg += "]\n"

        msg += "    coeff: ["
        if self.coeff.size == 0:
            msg += " to be computed "
        else:
            for k, ele in enumerate(self.coeff):
                if k > kmax - 1:
                    msg += ' ... '
                    break
                elif k == len(self.coeff) - 1:
                    msg += str(ele)
                else:
                    msg += str(ele) + " , "
        msg += "]\n"
        
        return msg


    def __init__(self, order, distrib, param):

        # check input dimension
        if len(distrib) != len(param):
            raise ValueError('distrib and param must have the same length')
        
        # assign main properties
        self.dim = len(distrib)
        self.order = order
        self.distrib = distrib
        self.param = param
        self.coeff = np.empty(0)
        self.grid = None
        self.level = None
        self.mu = None
        self.sigma = None

        (self.nt,
         self.multi_index,
         self.basis) = self.create_instance(order, distrib)
    

    def create_instance(self, order, distrib):
        """
        CREATE_INSTANCE creates and instance of the PolyChaos Class

        Paramaters
        ----------
        order (int) :
            order of the polynom
        distrib (list):
            type of distrubution ('u' for uniform and 'n' for normal)

        Returns
        -------
        nt (int) :
            size of the multivariate polynomials basis
        multi_index (ndarry):
            multi index useful (referred to the multivariate polynomials basis)
        basis (function):
            multivariate polynomials basis generator
        
        
        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 17.12.2018
        HISTORY:
        """

        # generate multi index
        multi_index, nt = self.generate_multi_index(order)

        # create multivariate polynomials basis 
        def basis(index, eps):
            """
            BASIS is the multivariate basis

            Parameters
            ----------
            index (int) :
                index of the basis (from 0 to nt)
            eps (int) :
                evaluation points:
                * from -1 to +1 for a uniform distribution,
                * from -inf to onf for a normal distribution.
            
            Return
            ------
            y (float) :
                value of the basis in eps --> y = psi(eps)
            
            AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
            DATE: 17.12.2018
            HISTORY:
            """
            # check input
            if index > (nt - 1):
                raise ValueError(f'max index possible is nt-1={self.nt-1}')
            if isinstance(eps, (list, tuple)):
                eps = np.array(eps)

            # get multi-index
            i = self.multi_index[index]
            
            # initialize output
            y = np.ones(eps.shape[0])
            # cycle on distrubutions (nt element)
            for k, dist in enumerate(distrib):
                if dist.upper() == 'U':
                    y = y * np.polyval(legendre(i[k]), eps[..., k])
                elif dist.upper() == 'N':
                    y = y * np.polyval(hermitenorm(i[k]), eps[..., k])
            
            return y
        
        return nt, multi_index, basis

        
    def generate_multi_index(self, order):
        """
        GENERATE_MULTI_INDEX provides all multi-indexes [i1, i2, ..., i_dim] whose sum <= order.
        Based on Kaarnioja2013 (program C.2) and Gerstner2007 (algorithm 8.1.1)

        Parameters
        ----------
        order (int) :
            order of the polynom
        
        Returns
        -------
        index (ndarray) :
            2D-ndarray including all multi-indexes with sum <= val
        cnt (int) :
            number of multi-indexes in index

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 12.12.2018
        HISTORY:
        """

        index = np.empty((0, self.dim), dtype=int)
        cnt = 0

        for val in range(order + 1):
            k = np.zeros(self.dim,dtype=int)
            khat = np.ones_like(k) * val    
            p = 0

            while k[self.dim - 1] <= val:
                if k[p] > khat[p]:
                    if (p + 1) != self.dim:
                        k[p] = 0
                        p += 1
                else:
                    khat[:p] = khat[p] - k[p]
                    k[0] = khat[0]
                    p = 0
                    cnt += 1
                    index = np.append(index, k.reshape(1,-1), axis=0)
                
                k[p] = k[p] + 1
        
        return index, cnt


    def norm_factor(self, multi_index):
        """
        NORM_FACTOR returns the normalization factor for the computation
        of the PCE coefficients.

        Parameters
        ----------
        multi_index (ndarray) :
            multidimensional index related to the multivariate basis of the PCE

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 29.12.2018
        HISTORY:
        """

        factor = 1
        for k, index in enumerate(multi_index):
            if self.distrib[k].upper() == 'U':
                factor = factor * (2 * index + 1) / 1
            elif self.distrib[k].upper() == 'N':
                factor = factor / math.factorial(index)
        
        return factor

    
    def _build_grid(self, level, verbose='y'):
        """
        _BUILD_GRID generates the Smolyak sparse grid and stores it in self.grid.

        Parameters
        ----------
        level (int) :
            level of the integration (used to generate the Smolyak Grid)
        verbose (str) :
            flag to enable informative text (default is 'y', i.e. enabled)
        """

        if verbose == 'y':
            t1 = timer()
            print("* generation of smolyak sparse grid ... ", end=' ', flush=True)

        self.grid = PceSmolyakGrid(self, level)
        self.level = level

        if verbose == 'y':
            t2 = timer()
            tel, unit = utl.human_readable_time(t2 - t1)
            print(f"done {tel :.3f} " + unit)


    def _compute_coefficients(self, unique_y, verbose='y'):
        """
        _COMPUTE_COEFFICIENTS computes the PCE coefficients given the function
        values at the unique points of the grid (self.grid.unique_x).

        Parameters
        ----------
        unique_y (ndarray) :
            function values at self.grid.unique_x (same order, first axis)
        verbose (str) :
            flag to enable informative text (default is 'y', i.e. enabled)
        """

        # evaluate function at all points
        # -------------------------------
        if verbose == 'y':
            t1 = timer()
            print(f"* build complete function output ({self.grid.x.shape[0]} points) ... ", end=' ', flush=True)

        y = unique_y[self.grid.inverse_index, ...]

        if verbose == 'y':
            t2 = timer()
            tel, unit = utl.human_readable_time(t2 - t1)
            print(f"done {tel :.3f} " + unit)

        # coefficient computation
        # -----------------------
        if verbose == 'y':
            t1 = timer()
            print("* coefficient computation ... ", end=' ', flush=True)

        # function to compute the k-th coefficient
        def compute_k_coeff(k):
            factor = self.norm_factor(self.multi_index[k])
            return factor * np.sum(y.flatten() * self.basis(k, self.grid.eps).flatten() * self.grid.weight.flatten())
        # parallel computation of all coefficients
        coeff = Parallel(n_jobs=-1, verbose=0)(map(delayed(compute_k_coeff), range(self.nt)))
        self.coeff = np.array(coeff)

        if verbose == 'y':
            t2 = timer()
            tel, unit = utl.human_readable_time(t2 - t1)
            print(f"done {tel :.3f} " + unit)


    def spectral_projection(self, fun, level, verbose='y'):
        """
        SPECTRAL_PROJECTION computes the PCE coefficient using the
        spectral projection method.

        Parameters
        ----------
        fun (function) :
            python function to be analyzed. It receives an ndarray with
            shape (n_points, dim) and must return the n_points function values.
        level (int) :
            level of the integration (used to generate the Smolyak Grid)
        verbose (str) :
            flag to enable informative text (default is 'y', i.e. enabled)

        See also
        --------
        export_grid, import_evaluations : same computation when the function
            is evaluated outside Python (or by someone else).

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 29.12.2018
        HISTORY:
        """

        # create sparse grid
        # ------------------
        self._build_grid(level, verbose)

        # evaluate function at unique points
        # ----------------------------------
        if verbose == 'y':
            t1 = timer()
            print(f"* evaluation of the function at {self.grid.unique_x.shape[0]} unique points ... ", end=' ', flush=True)

        unique_y = fun(self.grid.unique_x)

        if verbose == 'y':
            t2 = timer()
            tel, unit = utl.human_readable_time(t2 - t1)
            print(f"done {tel :.3f} " + unit)

        # coefficients
        # ------------
        self._compute_coefficients(unique_y, verbose)


    def export_grid(self, level, grid_file='pce_grid.npz', verbose='y'):
        """
        EXPORT_GRID generates the Smolyak sparse grid and saves it to file, so
        that the function can be evaluated outside Python (or by someone else).

        The function has to be evaluated at the points stored in the array
        'unique_x' of the saved file (shape (n_points, dim), one row per point,
        in global coordinates). The results must then be loaded with
        import_evaluations, keeping the same order of the points.

        The file is a standard NumPy .npz archive (no pickle) containing:
            unique_x, x, eps, weight, inverse_index : grid arrays
            dim, distrib, param, level, format_version : metadata used by
                import_evaluations to check consistency with the PolyChaos

        Parameters
        ----------
        level (int) :
            level of the integration (used to generate the Smolyak Grid)
        grid_file (str) :
            name of the .npz file (default is 'pce_grid.npz')
        verbose (str) :
            flag to enable informative text (default is 'y', i.e. enabled)

        Returns
        -------
        unique_x (ndarray) :
            points where the function has to be evaluated.

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 12.12.2026
        HISTORY:
        """

        # create sparse grid
        # ------------------
        self._build_grid(level, verbose)

        # save grid and metadata
        # ----------------------
        np.savez(grid_file,
                 unique_x=self.grid.unique_x,
                 x=self.grid.x,
                 eps=self.grid.eps,
                 weight=self.grid.weight,
                 inverse_index=self.grid.inverse_index,
                 dim=self.dim,
                 distrib=np.array([d.upper() for d in self.distrib]),
                 param=np.array(self.param, dtype=float),
                 level=level,
                 format_version=GRID_FORMAT_VERSION)

        if verbose == 'y':
            print(f"* smolyak sparse grid ({self.grid.unique_x.shape[0]} unique points) saved on file {grid_file}", flush=True)

        return self.grid.unique_x


    def import_evaluations(self, y_file, grid_file='pce_grid.npz', level=None, verbose='y'):
        """
        IMPORT_EVALUATIONS loads a grid created by export_grid and the function
        evaluations computed externally, then computes the PCE coefficients.

        Parameters
        ----------
        y_file (str) :
            .npz file with the function values stored with key 'y'.
            The first axis of 'y' must follow the order of 'unique_x' in
            grid_file. If the key 'x' is also present (points used for the
            evaluation), it is checked against 'unique_x'.
        grid_file (str) :
            .npz file created by export_grid (default is 'pce_grid.npz')
        level (int) :
            if provided, it is checked against the level stored in grid_file
            (default is None, i.e. no check)
        verbose (str) :
            flag to enable informative text (default is 'y', i.e. enabled)

        Raises
        ------
        ValueError :
            if the grid does not match this PolyChaos (dim, distrib, param,
            level) or if the evaluations do not match the grid.

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 12.12.2026
        HISTORY:
        """

        # load grid
        # ---------
        with np.load(grid_file, allow_pickle=False) as data:
            grid_data = {key: data[key] for key in data.files}

        # check metadata
        # --------------
        file_version = int(grid_data.get('format_version', 0))
        if file_version != GRID_FORMAT_VERSION:
            raise ValueError(f"'{grid_file}' has format_version={file_version}, expected {GRID_FORMAT_VERSION}")

        file_dim = int(grid_data['dim'])
        if file_dim != self.dim:
            raise ValueError(f"grid in '{grid_file}' has dim={file_dim}, but this PolyChaos has dim={self.dim}")

        file_distrib = [str(d) for d in grid_data['distrib']]
        self_distrib = [d.upper() for d in self.distrib]
        if file_distrib != self_distrib:
            raise ValueError(f"grid in '{grid_file}' has distrib={file_distrib}, but this PolyChaos has distrib={self_distrib}")

        self_param = np.array(self.param, dtype=float)
        if (grid_data['param'].shape != self_param.shape) or (not np.allclose(grid_data['param'], self_param)):
            raise ValueError(f"grid in '{grid_file}' has param={grid_data['param'].tolist()}, but this PolyChaos has param={self_param.tolist()}")

        file_level = int(grid_data['level'])
        if (level is not None) and (level != file_level):
            raise ValueError(f"grid in '{grid_file}' has level={file_level}, but level={level} was requested")

        self.grid = PceSmolyakGrid.from_arrays(grid_data['x'],
                                               grid_data['eps'],
                                               grid_data['weight'],
                                               grid_data['unique_x'],
                                               grid_data['inverse_index'])
        self.level = file_level

        if verbose == 'y':
            print(f"* smolyak sparse grid imported from file {grid_file}", flush=True)

        # load external evaluations
        # -------------------------
        with np.load(y_file, allow_pickle=False) as data:
            if 'y' not in data.files:
                raise ValueError(f"'{y_file}' must contain the function values with key 'y'")
            unique_y = np.array(data['y'])
            x_eval = np.array(data['x']) if 'x' in data.files else None

        n_points = self.grid.unique_x.shape[0]
        if unique_y.shape[0] != n_points:
            raise ValueError(f"'{y_file}' contains {unique_y.shape[0]} values, but the grid has {n_points} unique points")

        if x_eval is not None:
            if (x_eval.shape != self.grid.unique_x.shape) or (not np.allclose(x_eval, self.grid.unique_x)):
                raise ValueError(f"points 'x' in '{y_file}' do not match 'unique_x' of the grid (different points or different order)")

        if verbose == 'y':
            print(f"* external evaluations loaded from file {y_file}", flush=True)

        # coefficients
        # ------------
        self._compute_coefficients(unique_y, verbose)


    def norm_fit(self, plot='n'):
        """
        NORM_FIT computes 'mean' and 'standard deviation' using the
        PCE coefficient

        Parameters
        ----------
        plot (str) :
            'y' or 'n' to get the plot of the normal distribution (dafault is 'n')

        Returns
        -------
        hp (Figure) :
            handle to figure.
        
        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 29.12.2018
        HISTORY:
        """

        # evaluation of the mean
        self.mu = self.coeff[0]
        
        # evaluation of the standard deviation
        c_quad = self.coeff[1:] ** 2
        psi_quad = np.array([1/self.norm_factor(k) for k in self.multi_index[1:]])
        self.sigma = np.sqrt(np.sum(c_quad * psi_quad))

        if plot.lower() == 'y':
            # import plot libraries
            import matplotlib as mpl
            import matplotlib.pyplot as plt
            
            # check if mpl is interactive
            if not mpl.is_interactive():
                plt.ion()

            # create data
            x = np.linspace(-4*self.sigma, 4*self.sigma, 501) + self.mu
            y = 1 / np.sqrt(2 * np.pi * self.sigma**2) * np.exp(-(x - self.mu)**2 / (2 * self.sigma**2))

            # plot
            hp = plt.figure()
            plt.plot(x, y , linewidth=2)
            plt.xlabel('x', fontsize=14)
            plt.ylabel('y', fontsize=14)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            
            # text box
            ax = plt.gca()
            props = dict(boxstyle='round', facecolor='white', alpha=0.9, linewidth=2)
            ax.text(0.05, 0.95, f"$\\mu={self.mu :.4f}$\n$\\sigma={self.sigma  :.4f}$",
                    verticalalignment='top', bbox=props, fontsize=14, transform=ax.transAxes)
            
            # set grid and layout
            plt.grid()
            plt.tight_layout()
            
            # return handle to plot
            return hp
    

    def sobol(self, index):
        """
        SOBOL computes the Sobol' indices for a given PCE expansion.

        Paramaters
        ----------
        index (list) :
            list with index, e.g. [1,2] for having S12, [[1], [1,2,3]] for
            having S1 and S123
        
        Returns
        -------
        S (float or list) :
            foalt in case of only one index computed,
            list in case of more than one index computed.

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 11.02.2019
        HISTORY:
        """
        
        # check precedences
        if self.sigma is None:
            raise ValueError("norm_fit() must be called before sobol() can be executed")

        # handle input type
        if not isinstance(index[0], (list, tuple)):
            index = [index]
        
        sobol = []
        for idx in index:
            # create complementary index
            zero_based_index = [k - 1 for k in idx]
            all_index = np.array(range(len(self.distrib)))
            other_index = np.setdiff1d(all_index, zero_based_index)

            # find elements
            coeff_index = np.array([True] * (self.multi_index.shape[0] - 1))
            for ele in zero_based_index:
                coeff_index = coeff_index * (self.multi_index[1:, ele] != 0)
            for ele in other_index:
                coeff_index = coeff_index * (self.multi_index[1:, ele] == 0)
            
            # computation of the index
            c_quad = self.coeff[1:] ** 2
            psi_quad = np.array([1/self.norm_factor(k) for k in self.multi_index[1:]])
            sobol.append(np.sum(c_quad[coeff_index] * psi_quad[coeff_index]) / (self.sigma ** 2))
        
        # prepare output type
        if len(sobol) == 1:
            sobol = sobol[0]
        
        return sobol


    def evaluate(self, points):
        """
        EVALUATE uses the PCE to evaluate the function.

        Parametres
        ----------
        points (ndarray) :
            evaluation points in global coordinate
        
        Returns
        -------
        y (ndarray) :
            value of the function at points

        AUTHOR: Luca Giaccone (luca.giaccone@polito.it)
        DATE: 06.02.2019
        HISTORY:
        """

        if self.coeff.shape == (0, ):
            warnings.warn('PCE coeffiecients are not yet computed.')
        else:            
            # initialization
            std_points = np.zeros_like(points)

            # change of coordinates
            for k, (dist, param) in enumerate(zip(self.distrib, self.param)):
                if dist.upper() == 'U':
                    std_points[:, k] = (param[0] + param[1] - 2 * points[:, k]) / (param[0] - param[1])
                elif dist.upper() == 'N':
                    std_points[:, k] = (points[:,k] -  param[0]) / param[1]
            
            for k in range(self.nt):
                if k == 0:
                    y = self.coeff[k] * self.basis(k, std_points)
                else:
                    y += self.coeff[k] * self.basis(k, std_points)
            
            return y
        