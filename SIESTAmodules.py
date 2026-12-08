class Initialization:

    def ImportData(inputs):
        #
        # Imports a catalog from inputs
        #
        from os.path import exists
        from os import makedirs
        from astropy.io import fits
        from astropy.table import Table
        from sys import exit
        #Create directory in projects/, if one does not already exists
        if not exists( 'projects/{}'.format(inputs['project_name']) ):
            makedirs( 'projects/{}'.format(inputs['project_name']) )
        #Check if file exists
        if exists(inputs['cluster_path']):
            #Open fits file
            hdul = fits.open(inputs['cluster_path'])
            #Store data from file as DataFrame
            cluster_data = Table(hdul[1].data).to_pandas()
            # Close file
            hdul.close()
        #If not, interact
        else: 
            print('WARNING! Cluster path not found!')
            exit()
        #
        # Checks correspondence
        #
        columns_all = inputs['band_list']
        errors_all = inputs['error_list']
        columns_fit = list(set( inputs['mag_fit'] + sum([ c.split('-') for c in inputs['color_fit'] ],[]) ))
        raise_issue = False
        for call in columns_all:
            if call not in columns_fit:
                print("{} from 'band_list' is not present in either 'mag_fit' or 'color_fit', please remove it.".format(call))
                raise_issue = True
        for cfit in columns_fit:
            if cfit not in columns_fit:
                print("{} from either 'mag_fit' or 'color_fit' is not present in 'band_list', please remove it.".format(cfit))
                raise_issue = True
        if len(columns_all) != len(errors_all):
            print("Size of 'band_list' does not match the size of 'error_list'. Please check.")
            raise_issue=True
        if raise_issue:
            from sys import exit
            exit()
        #
        # Check if an input already exist for this project
        #
        if exists( 'projects/{}/inputs.pkl'.format(inputs['project_name']) ):
            print('**************************************************************************')
            print('                                 WARNING!                                 ')
            print('An input.pkl file already exists at projects/{}'.format(inputs['project_name']))
            print('By running this Notebook to the end you will replace your previous inputs!')
            print('**************************************************************************\n')
        #
        # Check for missing membership
        #
        if inputs['membership'] == None:
            cluster_data['MembershipDummy'] = 1
            inputs['membership'] = 'MembershipDummy'
        #
        # Check for missing errors
        #
        for i in range(0,len(inputs['error_list'])):
            if inputs['error_list'][i] == None:
                inputs['error_list'][i] = 'dummy_{}_err'.format( inputs['band_list'][i] )
                cluster_data['dummy_{}_err'.format( inputs['band_list'][i] )] = 0 

        #
        # Remove missing information from catalog 
        #
        from numpy import full, isfinite
        has_data_all = full( len(cluster_data) , True ) 
        cols = [ inputs['membership'] ] +  inputs['band_list']   +  inputs['error_list'] 
        for c in cols:
            has_data = isfinite( cluster_data[c].to_numpy() )
            print( 'Column {} has {} rows with missing data'.format( c, str(len(has_data)-sum(has_data)) ) )
            has_data_all &= has_data
        cluster_data = cluster_data.loc[has_data_all].reset_index(drop=True)
        #
        # Add color columns
        #
        for c in inputs['color_fit']:
            mag1,mag2 = c.split('-')
            cluster_data[c] = cluster_data[mag1]-cluster_data[mag2]      
        #
        # Return
        #
        return cluster_data


    def ApplyCuts(inputs,cluster_data):
        #
        # Remove data from cluster_data based on user choices registered in inputs
        #
        def Cut(data,operation,cut_value):
            if operation == '>':
                idx = data > cut_value
            elif operation == '>=':
                idx = data >= cut_value
            elif operation == '<':
                idx = data < cut_value
            elif operation == '<=':
                idx = data <= cut_value
            return idx
        #Iterate over cuts
        from numpy import full
        keep_all = full( len(cluster_data) , True ) 
        cuts = inputs['data_cuts']
        for c in cuts:
            column,operation,cut_value = c
            keep = Cut( cluster_data[column], operation, cut_value )
            print('Condition {} {} {} removes {} star(s)'.format(column,operation,cut_value, len(keep)-sum(keep) ))
            keep_all &= keep
        cluster_data_keep = cluster_data.loc[ keep_all ].reset_index(drop=True)
        cluster_data_remove = cluster_data.loc[ ~keep_all ].reset_index(drop=True)
        #
        # Figure
        #
        from astropy.stats import knuth_bin_width,scott_bin_width
        columns = [ inputs['membership'] ]  + inputs['color_fit'] +  inputs['mag_fit']
        coltype = ['memb'] + ['color']*len(inputs['color_fit']) + ['mag']*len(inputs['mag_fit']) 
        try: 
            bins = [ knuth_bin_width(cluster_data[c],return_bins=True)[1] for c in columns ]
        except:
            bins = [ scott_bin_width(cluster_data[c],return_bins=True)[1] for c in columns ]
        fig,ax = Plotting.CornerVariables( columns, coltype, [ cluster_data_remove,cluster_data_keep ],
                                           scatter_info = [ ('X',5,'tab:orange','none',0.5) , ('.',5,'tab:blue','tab:blue',0.5)  ],
                                           hist_info = [ ('bar','','tab:orange','none',0.5) , ('bar','xx','none','tab:blue',1)  ],
                                           bin_list=bins
                                            )
        ax[0,1].scatter([],[],marker='X',facecolor='tab:orange',edgecolor='none',label='Removed')
        ax[0,1].scatter([],[],marker='o',facecolor='tab:blue',edgecolor='none',label='Kept')
        ax[0,1].legend(loc='center')
        #
        # Return
        #
        return fig, cluster_data_keep
    
    def BinClusterData(inputs,cluster_data):
        #
        # Defines the binning to be applied in cluster_data
        #
        from astropy.stats import knuth_bin_width, scott_bin_width, freedman_bin_width
        from numpy import arange
        def Bin(data,option):
            if option == 'knuth':
                width, edges = knuth_bin_width( data , return_bins=True )
            elif option == 'freedman':
                width, edges = freedman_bin_width( data , return_bins=True )
            elif option == 'scott':
                width, edges = scott_bin_width( data , return_bins=True )
            else:
                width = option
                edges = arange( max(data), min(data)-2*width, -width )[::-1]
            return width , edges
        #Define columns
        columns = inputs['color_fit'] +  inputs['mag_fit']
        coltype = ['color']*len(inputs['color_fit']) + ['mag']*len(inputs['mag_fit']) 
        bins = inputs['color_binning'] +  inputs['mag_binning']
        #Iterate over columns
        widths = []
        edges = []
        nbins = []
        xmins = []
        xmaxs = []
        nbin_total = 1
        for i in range(0,len(columns)):
            #Apply binning
            w,e = Bin( cluster_data[columns[i]], bins[i]  )
            widths += [w]
            edges += [e]
            nbin = len(e)-1
            nbin_total *= nbin
            nbins += [nbin]
            xmins += [e[0]]
            xmaxs += [e[-1]]
            if isinstance(bins[i],str):
                print("Optimal bin width for column {} using {}'s rule: {:.4g} (number of bins: {})".format(columns[i],bins[i],w,nbin))
            else:
                print('User selected bin width for column {}: {:.4f} (number of bins: {})'.format(columns[i],bins[i],w,nbin))
        #Add relevant information to inputs
        inputs['bin_number'] = nbins
        inputs['bin_range'] = [ ( xmins[i],xmaxs[i] ) for i in range(0,len(nbins)) ]
        print('Total number of bins: {}'.format(nbin_total))
        #
        # Figure
        #
        fig,ax = Plotting.CornerVariables( columns, coltype, [ cluster_data],
                                           scatter_info = [ ('.',5,'tab:blue','tab:blue',0.5)  ],
                                           hist_info = [ ('bar','xx','none','tab:blue',1)  ],
                                           bin_list=edges
                                            )
        from matplotlib.patches import Rectangle
        for i in range(0,len(columns)):
            for j in range(0,len(columns)):
                if i>=j:
                    ax[i,j].set_xticks(edges[j],minor=True) 
                if i>j:
                    ax[i,j].set_yticks(edges[i],minor=True) 

                    ax[i,j].add_patch( Rectangle( [min(edges[j]),min(edges[i])], width=max(edges[j])-min(edges[j]), height=max(edges[i])-min(edges[i]),
                                                 edgecolor='none',facecolor='tab:orange',alpha=0.25,zorder=-1 ) )

                    ax[i,j].tick_params(axis='both',which='minor',colors='None')
                    ax[i,j].grid(which='minor',c='tab:grey',ls='-')
                    ax[i,j].xaxis.remove_overlapping_locs = False
                    ax[i,j].yaxis.remove_overlapping_locs = False
        #
        # Return
        #
        return fig

    def HistogramObservations(inputs,cluster_data):
        #
        # Evaluated the histogram of the cluster data
        #
        #
        # Fills data 
        #
        if inputs['random_iterations'] == 1:
            cluster_data_filled = cluster_data.copy()
        else:
            from scipy.stats import truncnorm
            from numpy import repeat
            from pandas import DataFrame
            cluster_data_filled = DataFrame( repeat(cluster_data.values, inputs['random_iterations'], axis=0), columns=cluster_data.columns )
            #Define truncated normal distribution
            def TN(mean,std,low,up):
                return truncnorm( (low-mean)/std, (up-mean)/std, loc=mean, scale=std)
            #Add noise to magnitudes
            for i in range(0,len(inputs['band_list'])):
                mag = inputs['band_list'][i]
                emag = inputs['error_list'][i]
                cluster_data_filled[mag] += cluster_data_filled[emag] * TN(mean=0,std=1,low=-3,up=3).rvs(len(cluster_data_filled),random_state=1+i)
            #Add color columns
            for c in inputs['color_fit']:
                mag1,mag2 = c.split('-')
                cluster_data_filled[c] = cluster_data_filled[mag1]-cluster_data_filled[mag2]      
        #Evaluates histogram
        columns = inputs['color_fit'] +  inputs['mag_fit']
        from fast_histogram import histogramdd
        HistObs = histogramdd( cluster_data_filled[columns].astype(float).to_numpy(), bins = inputs['bin_number'], range =inputs['bin_range'] ) / inputs['random_iterations']
        from numpy import sum as npsum
        inputs['cluster_size_eff'] = npsum(HistObs)
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        from numpy import linspace,histogram,histogram2d
        from matplotlib.ticker import AutoMinorLocator,FixedLocator
        bin_list = [ linspace( inputs['bin_range'][i][0],inputs['bin_range'][i][1],inputs['bin_number'][i] ) for i in range(0,len(columns))]
        coltypes = ['color']*len(inputs['color_fit']) + ['mag']*len(inputs['mag_fit']) 
        ncol = len(columns)
        #Create figure
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        #Iterate over subplots
        for i in range(0,ncol):
            y = columns[i]
            for j in range(0,ncol):
                x = columns[j]
                #Empty frames
                if i < j: ax[i,j].axis('off')
                #Same frame
                if i==j:
                    bins = bin_list[j]
                    counts,_ = histogram( cluster_data_filled[x], bins = bins )
                    center = [ 0.5*(bins[i]+bins[i+1]) for i in range(0,len(counts)) ]
                    counts = counts/inputs['random_iterations']
                    ax[i,j].bar( center,counts, width = bins[1]-bins[0] , facecolor='none', edgecolor='tab:blue', alpha=1, hatch='xx' )
                    ax[i,j].set_xlim(bins[0],bins[-1])
                    if (coltypes[i]=='mag'): ax[i,j].invert_xaxis() 
                #Different frame
                if i > j:
                    binx = bin_list[j]
                    biny = bin_list[i]
                    counts,_,_ = histogram2d( cluster_data_filled[x],cluster_data_filled[y], bins = [binx,biny])
                    counts = counts/inputs['random_iterations']
                    #ax[i,j].hist2d(cluster_data_filled[x],cluster_data_filled[y],
                    #               weights = ones(len(cluster_data_filled[y]))  / inputs['random_iterations'] ,
                    #               cmap='Blues',bins=[bin_list[j],bin_list[i]])
                    ax[i,j].imshow( counts.T, extent=( binx[0],binx[-1],biny[0],biny[-1]), origin='lower',aspect='auto' ,cmap='Blues')
                    ax[i,j].set_xlim(binx[0],binx[-1])
                    ax[i,j].set_ylim(biny[0],biny[-1])
                    if (coltypes[j]=='mag'): ax[i,j].invert_xaxis()
                    if (coltypes[i]=='mag'): ax[i,j].invert_yaxis()
                #Labels
                if i == ncol-1:
                    ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                if (j == 0)&(i>0):
                    ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                ax[i,j].xaxis.set_minor_locator(AutoMinorLocator())
                ax[i,j].yaxis.set_minor_locator(AutoMinorLocator())
                ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
        #Limits and ticks
        for i in range(0,ncol):
            for j in range(0,ncol):
                #if i>j:
                #    ax[i,j].set_xlim(ax[j,j].get_xlim())
                #if j>i:
                #    ax[i,j].set_ylim(ax[j,j].get_xlim())
                xticks = ax[ncol-1,j].get_xticks()
                ax[i,j].xaxis.set_major_locator(FixedLocator(xticks))
                if i<ncol-1:
                    ax[i,j].tick_params( axis='x', labelsize=0 )
                yticks = ax[i,0].get_yticks()
                ax[i,j].yaxis.set_major_locator(FixedLocator(yticks))
                if j>0:
                    ax[i,j].tick_params( axis='y', labelsize=0 )
                if j == i :
                    ax[i,j].set_yticks([])
        #Adjust
        fig.tight_layout()
        fig.subplots_adjust(hspace=0,wspace=0)

        #
        # Return
        #
        return fig, HistObs, cluster_data_filled
    
    def FirstBinaryFunction(inputs):
        #
        # Defines the initial parameters for the binary probability
        #
        # Parameters based on Offner+2023 - https://ui.adsabs.harvard.edu/abs/2023ASPC..534..275O/abstract
        from numpy import array
        primary_mass = array([0.0385, 0.065, 0.0875, 0.105, 0.1125, 0.225, 0.45, 1, 0.875, 1.125, 1.175, 2, 4, 6.5, 12.5, 33.5])
        primary_mass_err = array([0.0195, 0.015, 0.0075, 0.045, 0.0375, 0.075, 0.15, 0.25, 0.125, 0.125, 0.325, 0.4, 1, 1.5, 4.5, 16.5])
        multiple_frac = array([8, 15, 19, 20, 19, 23, 30, 46, 42, 50, 47, 68, 81, 89, 93, 96])/100
        multiple_frac_err = array([6, 4, 7, 4, 3, 2, 2, 3, 3, 4, 3, 7, 6, 5, 4, 4])/100
        #
        # Fit reference data
        #
        #Noise
        from numpy.random import RandomState
        RNG = RandomState(1)
        noise_g = RNG.normal(0,1,10000)
        noise_u = RNG.uniform(-1,1,10000)
        #Output arrays
        from numpy import zeros
        params_all = zeros( [10000,2] )
        perr_all = zeros( [10000,2] )
        #Supress warnings
        from numpy import seterr
        seterr(invalid='ignore')
        #Perform fits
        from scipy.optimize import curve_fit
        from numpy import diagonal
        for i in range(0,10000):
            params_i,pcov_i = curve_fit(MISC.BinaryFunction, 
                                        primary_mass+primary_mass_err*noise_u[i],
                                        multiple_frac+multiple_frac_err*noise_g[i], 
                                        p0=(1.1,0.8), sigma=multiple_frac_err )
            params_all[i,:] = params_i
            perr_all[i,:] = diagonal(pcov_i)**0.5
        #Average
        from numpy import mean,std
        params = [  mean(params_all[:,0]), mean(params_all[:,1]) ]
        perr =  [ (  mean(perr_all[:,i])**2 + std(params_all[:,i])**2  )**0.5 for i in (0,1)  ] 
        #Add to inputs
        inputs['binary_function_params'] = [ params[0] , params[1]]
        inputs['binary_function_err'] = [ perr[0] , perr[1]]
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots(1,1,layout='constrained')
        #Data
        ax.errorbar(primary_mass,multiple_frac,xerr=primary_mass_err,yerr=multiple_frac_err,fmt='o',c='k',label='Offner+2023')
        #Fit
        from numpy import linspace
        x = linspace(min(primary_mass),max(primary_mass),1000)
        y = MISC.BinaryFunction(x,params[0],params[1])
        ax.plot(x,y,label=r'$\sin\left[ \dfrac{{\pi/2}}{{ 1 + (M/{:.2f})^{{-{:.2f}}} }} \right]$'.format(params[1],params[0]))
        #
        y_low = MISC.BinaryFunction(x,params[0]-perr[0],params[1]-perr[1])
        y_up = MISC.BinaryFunction(x,params[0]+perr[0],params[1]+perr[1])
        ax.fill_between(x,y_low,y_up,zorder=-1,facecolor='tab:blue',edgecolor='none',alpha=0.5)
        #Details
        ax.legend()
        ax.set_xscale('log')
        from matplotlib.ticker import AutoMinorLocator
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_xlabel(r'$\log_{10}M/M_\odot$')
        ax.set_ylabel(r'Binary probability')
        #
        # Return
        #
        return fig
    
    def FirstRemovalFunction(inputs,cluster_data,cluster_data_filled):
        #
        # Defines the initial parameters for the probability of keeping an artificial star
        #
        #Luminosity function
        from astropy.stats import histogram,knuth_bin_width
        from numpy import array,linspace,arange
        #Reference width
        mag = inputs['band_for_removal']
        width0 = knuth_bin_width(cluster_data[mag],return_bins=False)
        #Empty parameters
        m0s = []
        ks = []
        err_m0s = []
        err_ks = []
        #
        # Tentative function
        #
        #Limits
        import matplotlib.pyplot as plt
        def TentativeFun(data, w,delta):
            #Limits
            magmin = data.min() -w + delta
            magmax = data.max() +w + delta
            mag_edges = arange( magmin,magmax,w )
            mag_counts, _  = histogram(data,bins=mag_edges)
            mag_frac = array(mag_counts)/sum(mag_counts)
            mag_center = array([ (mag_edges[i]+mag_edges[i+1])*0.5 for i in range(0,len(mag_frac))  ])
            from numpy import ones
            from numpy import argmax
            mag_peak = mag_center[argmax(mag_frac)]
            #Brighter than LF peak
            x1 = mag_center[mag_center<mag_peak]
            y1 = ones(len(x1))
            #Dimmer than photometric limit
            from numpy import zeros
            mag_width = mag_edges[1]-mag_edges[0]
            x2 = arange(mag_center[-1]+mag_width,mag_center[-1]+len(x1)*mag_width,mag_width)
            y2 = zeros(len(x2))
            #Middle
            x3 = arange(x1[-1]+mag_width,x2[0],mag_width)
            y3 = -1/(x2[0]-x1[-1])*x3 + x2[0]/(x2[0]-x1[-1])
            #Return
            from numpy import concatenate
            return concatenate([x1,x3,x2]), concatenate([y1,y3,y2]), x1[-1],x2[0], mag_center,mag_frac
        #Iterate over widths
        from numpy import arange,inf
        from tqdm import tqdm
        for w in tqdm(arange( 0.5*width0, 1.5*width0+0.01*width0, 0.25*width0 )):
            for delta in linspace( -0.5*w, 0.4*w, 10 ):
                #Function
                x,y,comp_lim,end_lim,_,_ = TentativeFun( cluster_data_filled[mag], w, delta )
                #
                # Fit attempt
                #
                from scipy.optimize import curve_fit            
                try:
                    params,pcov = curve_fit(MISC.RemovalFunction, x, y, p0=( 0.5*(comp_lim+end_lim) , 9/(end_lim-comp_lim) ), 
                                            bounds=([-inf,0],[inf,inf]  ) )
                    from numpy import diagonal
                    perr = diagonal(pcov)**0.5
                    #Append
                    m0s += [params[0]]
                    ks += [params[1]]
                    err_m0s += [perr[0]]
                    err_ks += [perr[1]]
                except:
                    ''
        #Average values
        from numpy import array,mean,std
        m0s = array(m0s)
        ks = array(ks)
        m0 = mean( m0s )
        k = mean( ks )
        err_m0 = ( std(m0s)**2 + mean( array(err_m0s) )**2 )**0.5
        err_k = ( std(ks)**2 + mean( array(err_ks) )**2 )**0.5
        #Add to inputs
        inputs['removal_function_params'] = [ m0, k ]
        inputs['removal_function_error'] = [ err_m0, err_k]
        inputs['phot_lim'] = cluster_data[mag].max()
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots(1,1,layout='constrained',figsize=(6,4))
        axt = ax.twinx()
        #Parameters
        _,_, _,_, mag_center,mag_frac = TentativeFun( cluster_data_filled[mag], width0, 0 )
        #PLots
        ax.bar(mag_center,mag_frac,width=width0,facecolor='tab:gray',edgecolor='none',alpha=0.5)
        from numpy import linspace
        x = linspace(mag_center[0],mag_center[-1],1000)
        y = MISC.RemovalFunction(x,m0,k)
        ylow = MISC.RemovalFunction(x,m0-err_m0,k-err_k)
        yup = MISC.RemovalFunction(x,m0+err_m0,k+err_k)
        axt.plot(x,y,lw=2,label = r'$ \frac{{1}}{{ 1 + \exp{{ +{:.4g}( {} - {:.4g} ) }} }}  $'.format( params[1],mag,params[0] ))
        axt.plot(x,ylow,lw=2,ls=':',c='tab:blue')
        axt.plot(x,yup,lw=2,ls=':',c='tab:blue')
        axt.legend()
        #Details
        ax.set_ylabel('Star fraction (histogram)')
        axt.set_ylabel('Keep probability (points/curve)')
        ax.set_xlabel(mag)
        #
        # Return
        #
        return fig
    
    def ErrorFunction(inputs,cluster_data):
        #
        # Evaluates error functions
        #
        error_functions = []
        #Iterate over mags
        from numpy import arange,append,isfinite
        for i in range(0,len(inputs['band_list'])):
            #Parameters
            mag = inputs['band_list'][i]
            emag = inputs['error_list'][i]
            w = inputs['mag_error_window'][i]
            #Limits
            mag_min = cluster_data[mag].min()
            mag_max = cluster_data[mag].max()
            mag_edges = arange(mag_min,mag_max,w)
            if mag_edges[-1] < mag_max: 
                mag_edges = append(mag_edges,mag_max)
            #Centers
            mag_mean = []
            err_median = []
            for j in range(0,len(mag_edges)-1):
                mag_mean_j = (mag_edges[j]+mag_edges[j+1])*0.5 
                err_median_j = cluster_data.loc[ (cluster_data[mag]>=mag_edges[j])&(cluster_data[mag]<=mag_edges[j+1]), emag ].median()
                if isfinite(err_median_j):
                    mag_mean += [ mag_mean_j ]
                    err_median += [ err_median_j ]
            #mag_mean = [ (mag_edges[j]+mag_edges[j+1])*0.5 for j in range(0,len(mag_edges)-1) ]
            #err_mean = [ cluster_data.loc[ (cluster_data[mag]>=mag_edges[j])&(cluster_data[mag]<=mag_edges[j+1]), emag ].mean() for j in range(0,len(mag_edges)-1) ]
            error_functions += [ (mag_mean,err_median) ]
        #Add to inputs
        inputs['error_functions'] = error_functions
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        from numpy import ceil
        #Create figure
        nbands = len(inputs['band_list'])
        ncols = 4
        nrows = int(ceil(nbands/ncols))
        
        fig = plt.figure(layout='constrained',figsize=(12,3*nrows))
        gs = fig.add_gridspec(nrows,ncols)
        for i in range(0,nbands):
            mag = inputs['band_list'][i]
            emag = inputs['error_list'][i]
            w = inputs['mag_error_window'][i]
            row = i // ncols ; col = i % ncols
            ax = fig.add_subplot(gs[row,col])
            ax.scatter( cluster_data[mag], cluster_data[emag],marker='o',edgecolor='tab:gray',facecolor='none',zorder=-1,label='Data',rasterized=True )
            ax.plot( error_functions[i][0], error_functions[i][1],lw=3 ,zorder=0)
            ax.scatter( error_functions[i][0], error_functions[i][1],marker='s',s=50,edgecolor='k',facecolor='tab:blue',zorder=1,label='{} dex median'.format(w),rasterized=True )
            ax.legend(loc='upper left')
            ax.set_title(mag)
            ax.set_xlabel('Magnitude')
            ax.set_ylabel('Magnitude error')
        #
        # Return
        #
        return fig   
    
    def ExtinctionCoeffs(inputs):
        #
        # Checks and warnings
        #
        if (inputs['extinction_law_type'] == 'Simple') & (inputs['fit_RV']==True):
            print('**************************************************************************')
            print('                                 WARNING!                                 ')
            print('RV cannot be fitted for extinction_law_type = Simple ')
            print("inputs['fit_RV'] was changed from True to False")
            print('**************************************************************************\n')
            inputs['fit_RV'] = False
        #
        if (inputs['fit_RV']==True) & (len(inputs['color_fit'])<2):
            print('**************************************************************************')
            print('                                 WARNING!                                 ')
            print('Ftting RV using a single color index is strongly discouraged')
            print('Make sure you have strong priors in your parameters before proceding')
            print('**************************************************************************\n')
        #
        from os.path import exists
        from sys import exit
        if not exists(inputs['extinction_law_file']):
            print('Isochrone grid path not found!')
            exit()
        #
        if not inputs['extinction_law_type'] in ('Simple', 'Ferreira+2026'):
            print('Invalid option for extinction_law_type!')
            exit()
        #
        # Import file
        #
        from pandas import read_csv
        if inputs['extinction_law_type'] == 'Simple':
            ExtinctionCoeffs = read_csv(inputs['extinction_law_file'],sep='\t',comment='#')
        if  inputs['extinction_law_type'] == 'Ferreira+2026':
            ExtinctionCoeffs = read_csv(inputs['extinction_law_file'],index_col=0,sep='\t',comment='#')
            #
            # More checks
            #
            for b in inputs['band_list']:
                if not b in ExtinctionCoeffs.columns.to_list():
                    print('Band {} from band_list is missing from file {}'.format(b,inputs['extinction_law_file']))
                    exit()
            #
            if inputs['extinction_law_type'] == 'Ferreira+2026':
                for row in ['a', 'b', 
                            'C000', 'C001', 'C002', 'C003', 'C004', 'C100', 
                            'C101', 'C102', 'C103', 'C104', 'C010', 'C011', 
                            'C012', 'C013', 'C014', 'C110', 'C111', 'C112', 
                            'C113', 'C114', 'C200', 'C201', 'C202', 'C203', 
                            'C204', 'C020', 'C021', 'C022', 'C023', 'C024']:  
                    if row not in list(ExtinctionCoeffs.index):
                        print('Row {} is missing from file {}'.format(row,inputs['extinction_law_file']))
                        exit()

        display(ExtinctionCoeffs[inputs['band_list']])
  
    def CheckIsochroneGrid(inputs,cluster_data):
        #
        # Verifies is isochrone grid exists and makes a tentative isochrone fit
        #
        from os.path import exists
        from sys import exit
        if not exists(inputs['grid_path']):
            print('Isochrone grid path not found!')
            exit()
        #
        # Get relevant information from the grid
        #
        MHdirs,mh_list,Agefiles,age_list = MISC.GetAgeMetList(inputs['grid_path'])
        #Add information to inputs
        inputs['log_age_lims'] = [ min(age_list), max(age_list) ]
        inputs['mh_lims'] = [ min(mh_list), max(mh_list) ]
        #Get precisions
        mh_precision = -1
        value = '0'
        MHtxt = MHdirs[0].replace('/','').replace('\\','')
        while value != 'd':
            value = MHtxt[::-1][mh_precision+1]
            mh_precision += 1
        inputs['mh_prec'] = mh_precision
        #
        age_precision = -1
        value = '0'
        Agetxt = Agefiles[0].replace('.dat','')
        while value != 'd':
            value = Agetxt[::-1][age_precision+1]
            age_precision += 1
        inputs['log_age_prec'] = age_precision
        #
        # Band correspondence
        #
        band_dic = {}
        for i in range(0,len(inputs['band_list'])):
            band_dic[ inputs['band_list'][i] ] =  inputs['band_list_iso'][i]
        print('Please check band correspondence (Obs : Iso)')
        print(band_dic)
        inputs['bands_obs_iso'] = band_dic
        #Add magnitudes and colores for the fits
        color_fit  = inputs['color_fit']
        mag_fit  = inputs['mag_fit']
        mag_fit_iso = []
        for m in mag_fit: 
            mag_fit_iso += [ band_dic[m] ]
        color_fit_iso = []
        for c in color_fit: 
            c1,c2 = c.split('-')
            color_fit_iso += [ '{}-{}'.format(band_dic[c1],band_dic[c2]) ]
        inputs['mag_fit_iso'] = mag_fit_iso
        inputs['color_fit_iso'] = color_fit_iso
        #
        #  Photometric limit
        #
        inputs['band_for_removal_iso'] = band_dic[inputs['band_for_removal']]
        #
        # Imports first isochrone
        #
        logage = inputs['starting_logage']
        mh = inputs['starting_mh']
        dm = inputs['starting_dm']
        av = inputs['starting_av']
        rv = inputs['RV_value']
        #filename
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                             precAge=age_precision,precMH=mh_precision).replace('-','n').replace('.','d')
        from pandas import read_csv
        iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #Displace isochrone
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        for band in inputs['band_list']:
            band_iso = band_dic[band]
            iso[band_iso] = DisplaceMagFun( iso[band_iso],dm,av, extinction_law_coeffs[band], rv, iso[inputs['log_effective_temperature']] )
            #(mag_abs, dm0, AV, band_coeffs, RV, logTe)
        #Add color
        for c in color_fit_iso:
            c1,c2 = c.split('-')
            iso[c] = iso[c1]-iso[c2]
        #Check for inclination angles
        if inputs['inclination'] != None:
            inputs['inc_angles'] = iso[ inputs['inclination'] ].unique()
        else:        
            inputs['inc_angles'] = None
        #
        # Figure
        #
        columns = color_fit + mag_fit
        columns_iso = color_fit_iso + mag_fit_iso
        coltype = ['color']*len(color_fit) + ['mag']*len(mag_fit) 
        fig,ax = Plotting.CornerVariablesSimple( columns, coltype, [ cluster_data],
                                                scatter_info = [ ('.',5,'tab:blue','tab:blue',0.5) ]
                                            )
        #Extinction coefficient list
        #a_list = inputs['extinction_coeffs'][0]
        #b_list = inputs['extinction_coeffs'][1]
        #coeff_list = []
        #coeff_dic = {}
        #for i in range(0,len(inputs['band_list'])):
        #    coeff_dic[inputs['band_list'][i]] = a_list[i]+b_list[i]/inputs['RV_value']
        #for c in color_fit: 
        #    c1,c2 = c.split('-')
        #    coeff_list += [ coeff_dic[c1]-coeff_dic[c2] ]
        #Magnitude coefficients
        mag_fit  = inputs['mag_fit']
        #for m in mag_fit: 
        #    coeff_list += [ coeff_dic[m] ]
        
        if len(columns)>2:
            #Iterate over subplots
            for i in range(0,len(ax)):
                for j in range(0,len(ax)):
                    if i >=j:
                        #Get limits
                        xlim = ax[i,j].get_xlim() ; ylim = ax[i,j].get_ylim()
                        #Plot
                        if inputs['inclination'] == None:
                            Plotting.Isochrone(ax[i,j],['k', '-', 2], iso, columns_iso[j],columns_iso[i+1])
                        else: 
                            Plotting.Isochrone(ax[i,j],['k', '-', 1.5], iso, columns_iso[j],columns_iso[i+1],rotation=True,inclination=inputs['inclination'])
                        #Enforce limits
                        ax[i,j].set_xlim(xlim)
                        ax[i,j].set_ylim(ylim)
        else:
            xlim = ax.get_xlim() ; ylim = ax.get_ylim()
            #Plot
            if inputs['inclination'] == None:
                Plotting.Isochrone(ax,['k', '-', 2], iso, columns_iso[0],columns_iso[1])
            else: 
                Plotting.Isochrone(ax,['k', ':', 1.5], iso, columns_iso[0],columns_iso[1],rotation=True,inclination=inputs['inclination'])
            #Enforce limits
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        #
        # Return
        #
        return fig, mh_list, age_list

    def EstimateSizes( inputs, HistObs ):
        #
        # Shows the variation of the loglikelihood with the population size
        #
        #Common parameters
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        phot_lim = inputs['phot_lim']
        removal_band = inputs['band_for_removal_iso']
        mini_label = inputs['initial_mass_iso']
        band_list = inputs['band_list_iso']
        color_list = inputs['color_fit_iso']
        binary_prob_params = inputs['binary_function_params']
        binary_min_mass_fraction = 0.6
        keeping_prob_params = inputs['removal_function_params']
        error_functions = inputs['error_functions']
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        #Dummy weights
        from numpy import ones
        Weights = ones( HistObs.shape )
        #Columns for fitting
        columns_fit_iso =  inputs['color_fit_iso'] + inputs['mag_fit_iso'] 
        #
        # Isochrone
        #
        logage = inputs['starting_logage']
        mh = inputs['starting_mh']
        dm = inputs['starting_dm']
        av = inputs['starting_av']
        rv = inputs['RV_value']
        from pandas import read_csv
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                        precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
        iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #
        # Displacement function
        #
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        #
        # Evaluates
        #
        initial_pop_size = 1000
        delta_size = 1000
        pop_size_list = []
        log_like_list = []
        times = []
        from fast_histogram import histogramdd
        from numpy import sum as npsum
        from time import perf_counter_ns
        while initial_pop_size < 1000000:
            #Random number sampling
            start = perf_counter_ns()
            RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(initial_pop_size,len(inputs['band_list_iso']))
            #SyntCMD
            syntCMD = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0, 
                                                    RNuniform,RNnormal,
                                                    IsoInterpFun,
                                                    extinction_law_coeffs,
                                                    DisplaceMagFun,
                                                    inputs['log_effective_temperature'],
                                                    phot_lim, removal_band,
                                                    mini_label,
                                                    binary_prob_params,binary_min_mass_fraction,
                                                    band_list,color_list,
                                                    error_functions,
                                                    keeping_prob_params,
                                                    inc_label,inc_angles,
                                                    extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
            #Histogram
            HistSyn = histogramdd( syntCMD[columns_fit_iso].astype(float).to_numpy(), bins = inputs['bin_number'], range = inputs['bin_range'] )
            HistSyn = HistSyn/npsum(HistSyn)*inputs['cluster_size_eff']
            #Add log likelihood
            log_like_list += [ MCMCsampling.logLikelihood(HistObs,HistSyn,Weights) ]
            end = perf_counter_ns()
            times += [(end - start)*1e-9]
            #Increase population size
            pop_size_list += [ initial_pop_size ]
            initial_pop_size += delta_size
            if initial_pop_size//delta_size > 9: delta_size*=10    
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        from numpy import array
        fig,ax = plt.subplots(2,1,layout='constrained',height_ratios=(2,1),sharex=True,figsize=(6,4))
        pop_size_list = array(pop_size_list)
        log_like_list = array(log_like_list)
        #
        # First plot: log likelihood evolution
        #
        ax[0].plot( pop_size_list, log_like_list )
        ax[0].scatter( pop_size_list, log_like_list,rasterized=True )
        ax[0].set_ylabel(r'$\ln\mathcal{L}$')
        #
        # Third plot: time
        #
        ax[1].plot(pop_size_list,times)
        ax[1].scatter(pop_size_list,times , rasterized=True)
        ax[1].set_ylabel(r'Comp. time (s)')
        ax[1].set_xlabel('Initial population size')
        ax[1].set_xscale('log')
        ax[1].set_yscale('log')
        #
        # Return 
        #
        return fig       
    
    def Likelihood1D( inputs, HistObs, mh_list, age_list ):
        #
        # Evaluate different likelihoods around the chosen initial fit
        #
        #Interpolate function
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        #Common parameters
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'],len(inputs['band_list_iso']))
        phot_lim = inputs['phot_lim']
        removal_band = inputs['band_for_removal_iso']
        mini_label = inputs['initial_mass_iso']
        band_list = inputs['band_list_iso']
        color_list = inputs['color_fit_iso']
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        binary_prob_params = inputs['binary_function_params']
        binary_min_mass_fraction = 0.6
        keeping_prob_params = inputs['removal_function_params']
        error_functions = inputs['error_functions']
        columns_fit_iso = inputs['color_fit_iso'] + inputs['mag_fit_iso']
        #Central values
        logage0 = inputs['starting_logage']
        mh0 = inputs['starting_mh']
        dm0 = inputs['starting_dm']
        av0 =  inputs['starting_av']
        #Function
        def logLike(logage,mh,dm,av,rv=inputs['RV_value']):
            #Isochrone
            filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                             precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
            from pandas import read_csv
            iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
            #Displace isochrone
            #for i in range(0,len(inputs['band_list_iso'])):
            #    iso[inputs['band_list_iso'][i]] += dm + av * ( inputs['extinction_coeffs'][0][i] + inputs['extinction_coeffs'][1][i]/inputs['RV_value']  )
            # Displacement function
            extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
            extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
            DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
            #SyntCMD
            syntCMD = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0, 
                                                    RNuniform,RNnormal,
                                                    IsoInterpFun,
                                                    extinction_law_coeffs,
                                                    DisplaceMagFun,
                                                    inputs['log_effective_temperature'],
                                                    phot_lim, removal_band,
                                                    mini_label,
                                                    binary_prob_params,binary_min_mass_fraction,
                                                    band_list,color_list,
                                                    error_functions,
                                                    keeping_prob_params,
                                                    inc_label,inc_angles,
                                                    extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
            #Histogram
            from fast_histogram import histogramdd
            from numpy import sum as npsum
            from numpy import ones
            HistSyn = histogramdd( syntCMD[columns_fit_iso].astype(float).to_numpy(), bins = inputs['bin_number'], range = inputs['bin_range'] )
            HistSyn = HistSyn/npsum(HistSyn)*inputs['cluster_size_eff']
            #Calculate
            return MCMCsampling.logLikelihood(HistObs,HistSyn,ones(HistObs.shape))
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots(1,4,layout='constrained',figsize=(12,4))
        #
        # Age
        #
        from numpy import argmin,array,arange
        age_list = sorted(age_list)
        idx_age = argmin( (logage0-array(age_list))**2 )
        indexes = arange( max([idx_age-10,0]),min([idx_age+10,len(age_list)]) ,1)
        ages = array(age_list)[indexes]
        loglikes = [ logLike( age, mh0, dm0, av0 ) for age in ages ]
        #Plot
        ax[0].plot(ages,loglikes)
        ax[0].scatter(ages,loglikes)
        ax[0].axvline(logage0,ls='--',c='k')
        ax[0].set_xlabel(r'$\log_{10}{\rm age}$')
        ax[0].set_ylabel(r'$\ln\mathcal{L}$')
        #
        # Metallicities
        #
        mh_list = sorted(mh_list)
        idx_mh = argmin( (mh0-array(mh_list))**2 )
        indexes = arange( max([idx_mh-10,0]),min([idx_mh+10,len(mh_list)]) ,1)
        mhs = array(mh_list)[indexes]
        loglikes = [ logLike( logage0, mh, dm0, av0 ) for mh in mhs ]
        #Plot
        ax[1].plot(mhs,loglikes)
        ax[1].scatter(mhs,loglikes)
        ax[1].axvline(mh0,ls='--',c='k')
        ax[1].set_xlabel(r'[M/H]')
        #
        # Distances
        #
        from numpy import linspace
        dms = linspace( max([dm0-0.5,-5]),dm0+0.5 , 20 )
        loglikes = [ logLike( logage0, mh0, dm, av0 ) for dm in dms ]
        #Plot
        ax[2].plot(dms,loglikes)
        ax[2].scatter(dms,loglikes)
        ax[2].axvline(dm0,ls='--',c='k')
        ax[2].set_xlabel(r'$(m-M)_0$')
        #
        # Extinction
        #
        exts = linspace( max([av0-0.2,0]),av0+0.2 , 20 )
        loglikes = [ logLike( logage0, mh0, dm0, ext ) for ext in exts ]
        #Plot
        ax[3].plot(exts,loglikes)
        ax[3].scatter(exts,loglikes)
        ax[3].axvline(av0,ls='--',c='k')
        ax[3].set_xlabel(r'$A_V$')
        #
        # Return figure
        #
        return fig
        
    def SyntheticCMD(inputs):
        #Interpolate function
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        #Common parameters
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'],len(inputs['band_list_iso']))
        phot_lim = inputs['phot_lim']
        removal_band = inputs['band_for_removal_iso']
        mini_label = inputs['initial_mass_iso']
        band_list = inputs['band_list_iso']
        color_list = inputs['color_fit_iso']
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        #
        # Isochrone
        #
        logage = inputs['starting_logage']
        mh = inputs['starting_mh']
        dm = inputs['starting_dm']
        av = inputs['starting_av']
        rv = inputs['RV_value']
        from pandas import read_csv
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                        precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
        iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #
        # Displacement function
        #
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        #
        # Sample syntCMDs
        #
        # IMF
        from numpy import inf
        binary_prob_params = [iso[mini_label].max()+1, inf]
        binary_min_mass_fraction = inputs['binary_min_mass_fraction']
        keeping_prob_params = [ phot_lim, inf]
        error_functions = [ ( inputs['error_functions'][i][0], [0]*len(inputs['error_functions'][i][0]) ) for i in range(0,len(inputs['band_list_iso'])) ] 
        #IMF sampling
        syntCMDimf = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0, 
                                                  RNuniform,RNnormal,
                                                  IsoInterpFun,
                                                  extinction_law_coeffs,
                                                  DisplaceMagFun,
                                                  inputs['log_effective_temperature'],
                                                  phot_lim, removal_band,
                                                  mini_label,
                                                  binary_prob_params,binary_min_mass_fraction,
                                                  band_list,color_list,
                                                  error_functions,
                                                  keeping_prob_params,
                                                  inc_label,inc_angles,
                                                  extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        # Binaries
        from numpy import inf
        binary_prob_params = inputs['binary_function_params']
        keeping_prob_params = [ phot_lim+1, inf]
        error_functions = [ ( inputs['error_functions'][i][0], [0]*len(inputs['error_functions'][i][0]) ) for i in range(0,len(inputs['band_list_iso'])) ] 
        #IMF sampling
        syntCMDbin = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0,
                                                  RNuniform,RNnormal,
                                                  IsoInterpFun,
                                                  extinction_law_coeffs,
                                                  DisplaceMagFun,
                                                  inputs['log_effective_temperature'],
                                                  phot_lim, removal_band,
                                                  mini_label,
                                                  binary_prob_params,binary_min_mass_fraction,
                                                  band_list,color_list,
                                                  error_functions,
                                                  keeping_prob_params,
                                                  inc_label,inc_angles,
                                                  extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        # Errors
        binary_prob_params = inputs['binary_function_params']
        keeping_prob_params = [ phot_lim+1, inf]
        error_functions = inputs['error_functions']
        syntCMDerr = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0,
                                                  RNuniform,RNnormal,
                                                  IsoInterpFun,
                                                  extinction_law_coeffs,
                                                  DisplaceMagFun,
                                                  inputs['log_effective_temperature'],
                                                  phot_lim, removal_band,
                                                  mini_label,
                                                  binary_prob_params,binary_min_mass_fraction,
                                                  band_list,color_list,
                                                  error_functions,
                                                  keeping_prob_params,
                                                  inc_label,inc_angles,
                                                  extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        # Final
        binary_prob_params = inputs['binary_function_params']
        keeping_prob_params = inputs['removal_function_params']
        error_functions = inputs['error_functions']
        syntCMDfin = SyntheticCMD.GenerateSyntCMD(iso,dm,av,rv,0,
                                                  RNuniform,RNnormal,
                                                  IsoInterpFun,
                                                  extinction_law_coeffs,
                                                  DisplaceMagFun,
                                                  inputs['log_effective_temperature'],
                                                  phot_lim, removal_band,
                                                  mini_label,
                                                  binary_prob_params,binary_min_mass_fraction,
                                                  band_list,color_list,
                                                  error_functions,
                                                  keeping_prob_params,
                                                  inc_label,inc_angles,
                                                  extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        #fig,ax = plt.subplots(2,4,figsize=(12,8),height_ratios=(1.5,1),layout='constrained')
        fig = plt.figure(figsize=(12,8),layout='tight')
        gs = fig.add_gridspec(2,12,height_ratios=(1.5,1))
        #
        # Synthetic CMD
        #
        mag = inputs['mag_fit_iso'][0]
        color = inputs['color_fit_iso'][0]
        ax = [ fig.add_subplot( gs[0,i:i+3] ) for i in (0,3,6,9) ]
        # First plot: IMF 
        ax[0].scatter( syntCMDimf[color],syntCMDimf[mag], marker='o', facecolor='tab:blue', edgecolor='tab:blue', s=10 , rasterized=True )
        ax[0].set_title('IMF sampling')
        # Second plot: Binary 
        isbin = syntCMDbin[mini_label+'_s'] >0
        ax[1].scatter( syntCMDbin.loc[isbin,color],syntCMDbin.loc[isbin,mag] , marker='o', facecolor='white', edgecolor='tab:orange', s=10 , rasterized=True )
        ax[1].scatter( syntCMDbin.loc[~isbin,color],syntCMDbin.loc[~isbin,mag] , marker='o', facecolor='tab:blue', edgecolor='tab:blue', s=10 , rasterized=True )
        ax[1].set_title('Binary addition')
        # Third plot: Error
        isbin = syntCMDerr[mini_label+'_s'] >0
        ax[2].scatter( syntCMDerr.loc[isbin,color],syntCMDerr.loc[isbin,mag] , marker='o', facecolor='white', edgecolor='tab:orange', s=10 , rasterized=True )
        ax[2].scatter( syntCMDerr.loc[~isbin,color],syntCMDerr.loc[~isbin,mag]  , marker='o', facecolor='tab:blue', edgecolor='tab:blue', s=10 , rasterized=True )
        ax[2].set_title('Error simulation')
        # Fourth plot: Removal
        isbin = syntCMDfin[mini_label+'_s'] >0
        ax[3].scatter( syntCMDfin.loc[isbin,color],syntCMDfin.loc[isbin,mag]  , marker='o', facecolor='white', edgecolor='tab:orange', s=10  , rasterized=True)
        ax[3].scatter( syntCMDfin.loc[~isbin,color],syntCMDfin.loc[~isbin,mag] , marker='o', facecolor='tab:blue', edgecolor='tab:blue', s=10 , rasterized=True )
        isbin = syntCMDerr[mini_label+'_s'] >0
        ax[3].scatter( syntCMDerr[color],syntCMDerr[mag] , marker='o', facecolor='lightgray', edgecolor='lightgray', s=10 ,zorder=-1 , rasterized=True)
        ax[3].set_title('Stellar removal')
        #Isochrone
        for band in inputs['band_list']:
            band_iso = inputs['bands_obs_iso'][band]
            iso[band_iso] = DisplaceMagFun( iso[band_iso],dm,av, extinction_law_coeffs[band_iso], rv, iso[inputs['log_effective_temperature']] )
        for c in inputs['color_fit_iso']:
            c1,c2 = c.split('-')
            iso[c] = iso[c1]-iso[c2]
        isoplot = iso.loc[iso[removal_band]<=phot_lim+1]        
        for j in (0,1,2,3):
            if inputs['inclination'] == None:
                Plotting.Isochrone(ax[j],['k', ':', 2], isoplot, color, mag)
            else: 
                Plotting.Isochrone(ax[j],['k', ':', 2], isoplot, color, mag, rotation=True,inclination=inputs['inclination'])
            ax[j].invert_yaxis()
            ax[j].set_xlabel(color.replace('-','$-$'))
        ax[0].set_ylabel(mag)
        #
        # Other info
        #
        ax = [ fig.add_subplot( gs[1,i:i+4] ) for i in (0,4,8) ]
        mag = removal_band
        #First: IMF
        #
        def Kroupa(m,m_inf,m_sup):
            from numpy import zeros
            if m_sup <=0.5:
                return 0.3/(m_inf**-0.3 - m_sup**-0.3) * m**-1.3
            elif m_inf > 0.5:
                return 1.3/(m_inf**-1.3 - m_sup**-1.3) * m**-2.3
            else:
                a = 1/( (m_inf**-0.3 - 0.5**-0.3)/0.3 + 0.5*(0.5**-1.3 - m_sup**-1.3)/1.3 )
                b = 0.5*a
                pdf = zeros(len(m))
                pdf[m<=0.5] = a* m[m<=0.5]**-1.3
                pdf[m>0.5] = b* m[m>0.5]**-2.3
                return pdf
        from astropy.visualization import hist
        h = hist( syntCMDimf[mini_label+'_p'], bins='knuth',ax=ax[0],histtype ='stepfilled',facecolor='tab:blue',alpha=0.5, density=True ,label='Sampled (before removal)')
        from numpy import linspace
        m = linspace(h[1][0], h[1][-1],1000)
        imf = Kroupa( m, m[0], m[-1] )
        ax[0].plot(m,imf,c='k', label='Kroupa 2001')
        ax[0].legend()
        ax[0].set_xlabel(r'Mass ($M_\odot$)')
        ax[0].set_ylabel(r'Density ($M_\odot^{-1}$)')
        #Second: binaries
        syntCMDbin['IsBin'] = syntCMDbin[mini_label+'_s'] > 0
        mass_mean = [ (h[1][i]+h[1][i+1])*0.5 for i in range(0,len(h[1])-1) ]
        binf_mean = []
        for i in range(0,len(h[1])-1):
            slice =  syntCMDbin.loc[ (syntCMDbin[mini_label+'_p']>=h[1][i])&(syntCMDbin[mini_label+'_p']<h[1][i+1]) ]  
            binf_mean += [ slice['IsBin'].sum()/len(slice) ]
        from numpy import ceil, floor
        m = linspace(max([floor(m[0]),iso[mini_label].min()]),ceil(m[-1]))
        binf = MISC.BinaryFunction(m,binary_prob_params[0],binary_prob_params[1]) 
        ax[1].scatter(mass_mean,binf_mean,label='Sampled (before removal)',edgecolor='tab:orange',facecolor='none' , rasterized=True)
        ax[1].plot(m,binf,c='k',label='Offner et al., 2023')
        ax[1].legend()
        ax[1].set_xlabel(r'Primary star mass ($M_\odot$)')
        ax[1].set_ylabel(r'Binary fraction')
        # Third: removal
        h1 = hist( syntCMDerr[mag], bins='knuth',ax=ax[2],histtype ='stepfilled',facecolor='tab:gray',alpha=0.5, label='Before')
        h2 = hist( syntCMDfin[mag], bins=h1[1],ax=ax[2],histtype ='stepfilled',facecolor='none',edgecolor='tab:green',hatch='xxx', label='After')
        ax[2].scatter([],[],c='k',marker='x',label='Frac. rmv.')
        ax[2].legend(loc='center left')
        mags = linspace(h1[1][0], h1[1][-1],1000)
        keep = MISC.RemovalFunction(mags,inputs['removal_function_params'][0],inputs['removal_function_params'][1])
        axt = ax[2].twinx()
        axt.plot(mags,keep,c='k',ls='-')
        axt.scatter( [ 0.5*(h1[1][i+1]+h1[1][i]) for i in range(0,len(h1[0])) ] , h2[0]/h1[0],c='k',marker='x' )
        axt.set_ylabel('Keeping probability (line)')
        ax[2].set_ylabel('Number of sampled stars (histograms)')
        ax[2].set_xlabel(mag)
        #
        # Return
        #
        return fig

    def PriorSelection(inputs,mh_list,age_list):
        #
        # Plots the choice of priors from the user
        #
        #Parameter list
        parameters = ['logage','mh','dm','av','dav_av']
        title = [r'$\log_{10}{\rm age}$','[M/H]',r'$(m-M)_0$',r'$A_V$',r'$\delta A_V/A_V$']
        if inputs['fit_RV']:
            parameters += ['rv']
            title += [r'$R_V$']
        #Limits list
        from numpy import inf
        parameter_limit = {'logage': (min(age_list),max(age_list)),
                           'mh': (min(mh_list),max(mh_list)),
                           'dm': (-5,inf),
                           'av': (0,inf),
                           'dav_av': (0,1),
                           'rv': (0,inf)}
        # Figure
        import matplotlib.pyplot as plt
        if inputs['fit_RV']:
            fig,ax = plt.subplots(1,6,layout='constrained',figsize=(12,3))
        else:
            fig,ax = plt.subplots(1,5,layout='constrained',figsize=(10,3))
        counter = 0
        #Iterate over parameters
        from numpy import linspace,exp
        for p in parameters:
            #Function name
            function = inputs['{}_prior'.format(p)][0]
            #
            # Checking limits
            #
            #Get user defined limits
            x0 = inputs['{}_prior'.format(p)][-2]
            x1 = inputs['{}_prior'.format(p)][-1]
            #Check if limits are adequate
            if x0 < parameter_limit[p][0]:    
                print('WARNING! Lower limit {0} for {1} is smaller than {2}. Switching to {2} instead!'.format(x0, p , parameter_limit[p][0]))
                inputs['{}_prior'.format(p)][-2] = parameter_limit[p][0]
            if x1 > parameter_limit[p][1]:    
                print('WARNING! Upper limit {0} for {1} is smaller than {2}. Switching to {2} instead!'.format(x1, p , parameter_limit[p][1]))
                inputs['{}_prior'.format(p)][-1] = parameter_limit[p][1]
            #Getting parameters
            params =  inputs['{}_prior'.format(p)][1:]
            #
            # Plotting function
            #
            logprior = MCMCsampling.logPriorSelection(function)
            #Evaluating values for the prior
            x = linspace( params[-2], params[-1], 1000 )
            prob = [ exp(logprior( value, params)) for value in x ] 
            for i in [0,-1]: ax[counter].axvline(x[i],c='k',ls='--')
            # Ploting
            ax[counter].plot(x,prob,label='Function')
            if p == 'dav_av': 
                x0 = 0
            elif p == 'rv':
                x0 = inputs['RV_value']
            else:
                x0=inputs['starting_{}'.format(p)]
            ax[counter].scatter( x0 , max(prob)/2,
                                 facecolor='tab:red', edgecolor='k',marker='X',s=100 ,
                                 label='Starting value' , rasterized=True)
            #Details
            ax[counter].set_ylim(bottom=0)
            ax[counter].set_xlabel('Parameter')
            ax[counter].set_title(title[counter])
            #
            # Counter
            #
            counter+=1
        ax[0].legend()
        ax[0].set_ylabel('Prob. (not normalized)')
        #
        # Return
        #
        return fig
    
    def LikelihoodWeights( inputs, HistObs,cluster_data ):
        #
        # Defines weights for the likelihood
        #
        #Cut function
        def Cut(data,operation,cut_value,value_ref):
            cut_value_round = MISC.Round_to_Ref(cut_value,value_ref)
            if operation == '>':
                idx = data >= cut_value_round
            if operation == '<':
                idx = data <= cut_value_round
            return idx
        #Columns
        columns = inputs['color_fit'] + inputs['mag_fit']
        coltypes = ['col']*len(inputs['color_fit']) + ['mag']*len(inputs['mag_fit'])
        #Binning
        from numpy import linspace,array
        bin_edges = [ linspace( inputs['bin_range'][i][0],inputs['bin_range'][i][1] , inputs['bin_number'][i]+1 ) for i in range(0,len(columns)) ]
        bin_centers = [  array( [ (bin_edges[j][i]+bin_edges[j][i+1])*0.5 for i in range(0,len(bin_edges[j])-1) ] )  for j in range(0,len(columns)) ]
        #
        # Apply cuts
        #
        from numpy import full
        indexes_weight = [ full( len(b)-1,  True ) for b in bin_edges]
        for cut in inputs['weight_region']:
            #Check the variable
            if cut[0] not in columns:
                print('Variable {} is not in {}'.format(cut[0], columns))
                print('Choose a valid option!')
                from sys import exit ; exit()
            #Finds the index
            i = -1 ; match = False
            while not match:
                i+=1
                if cut[0] == columns[i]: 
                    match=True
            #Apply the cut
            indexes_weight[i] &= Cut( bin_centers[i], cut[1], cut[2], bin_edges[i] )
        #
        # Evaluate weights
        #
        #Define weight region
        region_weight = full( HistObs.shape,  True, dtype=bool)
        from numpy import meshgrid
        for m in meshgrid(*indexes_weight,indexing='ij'):
            region_weight &= m
        region_else = ~region_weight
        #Find non-empty bins
        non_empty = HistObs>1
        #Number of non empty bins
        from numpy import sum as npsum
        Nin = npsum( (non_empty)&(region_weight) )
        Nout = npsum( (non_empty)&(region_else) )
        #Basic weight matrix
        from numpy import ones
        WeightMatrix = ones(HistObs.shape)
        print(Nin,Nout)
        if Nout == 0:
            print('There are no bins with >1 star outside of the weight region... (by accident or design?)')
            print('No weights will be applied!')
        elif Nin == 0:
            print('There are no bins with >1 star inside of the weight region... (by accident or design?)')
            print('No weights will be applied!')
        else:       
            WeightMatrix[region_weight] *= Nout/Nin
        #
        # Print
        #
        print('Weighed region is marked as black in the Figure')
        print('\t Total number of non-empty bins: {}'.format(npsum(non_empty)))
        print('\t Number of non-empty bins inside weighed region: {}'.format(Nin))
        print('\t Number of non-empty bins outside weighed region: {}'.format(Nout))
        print('\t Weights applied: {:.4g} in and 1 out'.format(Nout/Nin))

        #
        # Figure
        #
        import matplotlib.pyplot as plt
        ncol = len(columns)-1
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        if ncol>1:
            #Iterate over subplots
            for i in range(0,ncol):
                y = columns[i+1]
                for j in range(0,ncol):
                    x = columns[j]
                    #Empty frames
                    if i < j: ax[i,j].axis('off')
                    else:
                        mesh1,mesh2 = meshgrid(indexes_weight[j],indexes_weight[i+1],indexing='ij')
                        arr = mesh1 & mesh2
                        limits = inputs['bin_range'][j] + inputs['bin_range'][i+1]
                        ax[i,j].imshow(arr.T,extent=limits,aspect='auto',cmap='binary',origin='lower')
                        ax[i,j].scatter(cluster_data[x],cluster_data[y],marker='.',s=10,c='tab:blue',alpha=1,rasterized=True)
                        ax[i,j].grid(which='minor',c='tab:grey',ls=':')
                        #Ticks
                        ax[i,j].set_xticks(bin_edges[j],minor=True) 
                        ax[i,j].set_yticks(bin_edges[i+1],minor=True)
                        ax[i,j].tick_params(axis='both',which='minor',colors='None')
                        ax[i,j].xaxis.remove_overlapping_locs = False
                        ax[i,j].yaxis.remove_overlapping_locs = False
                        ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
                        if (coltypes[j]=='mag'): ax[i,j].invert_xaxis() 
                        if (coltypes[i+1]=='mag'): ax[i,j].invert_yaxis() 
                    #Labels
                    if i == ncol-1:
                        ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                    if j == 0:
                        ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                    ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
        else:
            x = columns[0]
            y = columns[1]
            limits = inputs['bin_range'][0] + inputs['bin_range'][1] 
            ax.imshow(WeightMatrix.T,extent=limits,aspect='auto',cmap='binary',origin='lower')
            ax.scatter(cluster_data[x],cluster_data[y],marker='.',s=10,c='tab:blue',alpha=1,rasterized=True)
            #Ticks
            ax.set_xticks(bin_edges[0],minor=True) 
            ax.set_yticks(bin_edges[1],minor=True)
            ax.tick_params(axis='both',which='minor',colors='None')
            #Grid
            ax.grid(which='minor',c='tab:grey',ls=':')
            ax.xaxis.remove_overlapping_locs = False
            ax.yaxis.remove_overlapping_locs = False
            ax.tick_params(axis='both',which='both',direction='in',right=True,top=True)
            ax.set_xlabel( x.replace('-',r'$-$') )
            ax.set_ylabel( y.replace('-',r'$-$') )
            if (coltypes[0]=='mag'): ax.invert_xaxis()
            if (coltypes[1]=='mag'): ax.invert_yaxis()
            fig.tight_layout()
        #
        # Return
        #
        return fig, WeightMatrix

    def SaveInputs(inputs,figs,cluster_data,HistObs,WeightMatrix):
        #
        # Save the results of the Initialization Notebook
        #
        path = 'projects/{}'.format(inputs['project_name'])
        #Save inputs
        from pickle import dump
        with open('{}/inputs.pkl'.format(path), 'wb') as file: dump(inputs, file)
        filename = 'projects/{}/inputs_copy.dat'.format(inputs['project_name'])
        inputsfile = open(filename,'w')
        for k in inputs.keys():
            inputsfile.write('{}:'.format(k))
            inputsfile.write('\t{}\n'.format(inputs[k]))
        inputsfile.close()
        # Save figures
        from matplotlib.backends.backend_pdf import PdfPages
        pdf = PdfPages('{}/inputs_figures.pdf'.format(path))
        for key in figs.keys():
            pdf.savefig(figs[key])
        pdf.close()
        #Save cluster data
        from astropy.table import Table
        Table().from_pandas(cluster_data).write('{}/cluster_data.fits'.format(path),overwrite=True)
        #Save histogram 
        from numpy import save
        save( '{}/HessObserved.npy'.format(path) , HistObs)
        save('{}/Weights.npy'.format(path) , WeightMatrix)
        #
        # Interact
        #
        print('Inputs saved! Check files in {}'.format(path))
        print('')
        print('Now you can perform the MCMC sampling by running:')
        print('')
        print('\t python RunMCMCsampling.py {}'.format(inputs['project_name']))
        
class SyntheticCMD:

    def RandomNumberGenerator(synt_pop_size,n_bands,seed=1):
        #
        # Generated random numbers for synthetic stars
        #
        #Random state
        from numpy.random import RandomState
        RNG = RandomState(seed)
        #Sample uniform random numbers
        # - 1 for sampling the primary star mass
        # - 1 for the inclination angle
        # - 1 for deciding if the star will be a binary or not
        # - 1 for sampling the secondary star mass
        # - 1 for deciding if the star will be removed or not
        RNuniform = RNG.random([synt_pop_size,6])
        #Sample Gaussian random numbers
        # - n_bands for the photometric errors in each band
        # - 1 for differential reddening
        from scipy.stats import truncnorm
        def truncated_normal(mean,std,low,up):
            return truncnorm( (low-mean)/std, (up-mean)/std, loc=mean, scale=std)
        RNnormal = truncated_normal(mean=0,std=1,low=-3,up=3).rvs([synt_pop_size,n_bands+1],random_state=seed)
                    #truncated_normal(mean=0,std=1,low=-3,up=3).rvs([synt_pop_size,n_bands],random_state=RNG.randint(seed))]
        #
        # Return
        #
        return RNuniform,RNnormal

    def L3imfMassSampling(m_inf ,m_sup, random_numbers):
        #
        # From a set of random numbers, sample masses that will follow the L3 IMF from Maschberger+2012 between m_inf and m_sup
        #   - The L3 IMF is a 3-parameter function optimized to reproduce the Kroupa2001 and Chabrier 2003 MFs but with a closed-form cumulative function + no changes in behavior
        #   - See more in https://ui.adsabs.harvard.edu/abs/2013MNRAS.429.1725M/abstract
        #
        def Auxiliary(m,mu,alpha_sub,beta_sub):
            return ( 1 + (m/mu)**alpha_sub )**beta_sub
        # Function parameters
        alpha_sub = -1.3 # 1 - 2.3
        beta_sub =  -0.4 # 1 - 1.4
        mu = 0.2 # in solar masses
        #Evaluate normalized auxliary function
        Grenorm = random_numbers * ( Auxiliary(m_sup,mu,alpha_sub,beta_sub) - Auxiliary(m_inf,mu,alpha_sub,beta_sub) ) + Auxiliary(m_inf,mu,alpha_sub,beta_sub)
        #Evaluate masses
        sampled_masses = mu * ( Grenorm**(1/beta_sub) - 1 )**( 1/alpha_sub )
        return sampled_masses
        
    def InterpolateStarsNoRot(isochrone,var_label,mini_label,sampled_masses,sampled_incangles=None,inc_label=None,inc_angles=None):
        #
        # Interpolates values from an isochrone
        # In the isochrone, var_label specifies which variable will be interpolated as a function of the initial mass (labeled as mini_label)
        # Data will be interpolated at values of initial mass in sampled_masse
        # sampled_incangles, inc_label , and inc_angles are not used and are here for consistency
        #
        #Import libraries
        from numpy import interp
        #Interpolate
        return interp( sampled_masses, isochrone[mini_label], isochrone[var_label] )
    
    def InterpolateStarsRot(isochrone,var_label,mini_label,sampled_masses,sampled_incangles,inc_label,inc_angles):
        #
        # Interpolates values from an isochrone
        # In the isochrone, var_label specifies which variable will be interpolated as a function of the initial mass and inclination angle (labeled as mini_label and inc_label)
        # Data will be interpolated at values of initial mass in sampled_masse
        # sampled_incangles and inc_angles are the sampled inclination angles and the inclination angles in the isochrones
        #
        #Variale grid
        var_grid = isochrone[var_label].to_numpy().reshape(len(inc_angles),-1).T
        #Interpolator
        from scipy.interpolate import RegularGridInterpolator
        interpolator = RegularGridInterpolator( (isochrone.loc[isochrone[inc_label]==0, mini_label].to_numpy(), inc_angles)  , var_grid )
        #Interpolate
        return interpolator((sampled_masses,sampled_incangles))

    def GenerateSyntCMD(isochrone,dm,av,rv,dav,
                        RNuniform,RNnormal,IsoInterpFun,
                        extinction_law_coeffs,DisplaceMagFun,log_teff_label,
                        phot_lim, removal_band,
                        mini_label,
                        binary_prob_params,binary_min_mass_fraction,
                        band_list,color_list,
                        error_functions,
                        keeping_prob_params,
                        inc_label,inc_angles,
                        extra_columns = []):
        #
        # Generates a synthetic population
        #   - isochrone: isochrone over which the syntCMD will be sampled
        #   - dm,av,rv: values of the distance modulus, AV extinction coefficient and RV extinciton constant
        #   - dav: value of differential reddening
        #   - RNuniform and RNnormal are arrays of random numbers used for sampling the population
        #   - extinction_law_coeffs: pandas Dataframe with coefficients for displacing magntiudes
        #   - DisplaceMagFun: function for displacing magnitudes
        #   - log_teff_label: log for effective temperature label in the isochrone
        #   - IsoInterpFun: function for interpolating masses
        #   - phot_lim, removal_band: photometric limit (expressed as removal_band, which is also used for stellar removal)
        #   - mini_label: label for initial mass
        #   - binary_prob_params: parameters of the binary function
        #   - binary_min_mass_fraction: minimum mass fraction for the sampled binaries
        #   - band_list,color_list: list of bands and colors for the synthetic CMD
        #   - error_functions: error functions for parameters 
        #   - keeping_prob_params: parameters for the stellar removal function
        #   - inc_label: label for the inclination angles
        #   - inc_angles: list with the unique inclination angles
        #   - extra_columns: list with labels for extra columns from the isochrone to sample
        #
        # Create DataFrame
        from pandas import DataFrame
        syntCMD = DataFrame()
        #Displace isochrone
        reference_mags = DisplaceMagFun( isochrone[removal_band],dm,av,extinction_law_coeffs[removal_band],rv,isochrone[log_teff_label] )
        #Photometric limit
        iso = isochrone.loc[ reference_mags < phot_lim + 1 ]
        #Sample inclination angle
        from numpy import arccos,pi
        syntCMD['IncAngle'] = arccos( 1 - RNuniform[:,0]  ) * 180/pi
        # 
        # Sample masses for primary star
        #
        #Mass limit
        min_mass_iso_true = isochrone[mini_label].min()
        min_mass_iso = iso[mini_label].min()
        max_mass_iso = iso[mini_label].max()
        #Sample initial mass
        syntCMD[mini_label+'_p'] = SyntheticCMD.L3imfMassSampling( min_mass_iso ,max_mass_iso, RNuniform[:,1] )
        #Interpolate extra columns
        for c in extra_columns:
            syntCMD[c+'_p'] = IsoInterpFun(isochrone,c,mini_label,syntCMD[mini_label+'_p'],sampled_incangles=syntCMD['IncAngle'],inc_label=inc_label,inc_angles=inc_angles)
        #
        # Sample masses for secondary star
        #
        #Indexes of binarys
        is_binary = RNuniform[:,2] <= MISC.BinaryFunction(syntCMD[mini_label+'_p'],binary_prob_params[0],binary_prob_params[1])
        syntCMD['IsBinary'] = is_binary
        #Sample initial mass
        syntCMD[mini_label+'_s'] = 0.0
        from numpy import maximum
        syntCMD.loc[is_binary,mini_label+'_s'] = SyntheticCMD.L3imfMassSampling( maximum( binary_min_mass_fraction*syntCMD.loc[is_binary,mini_label+'_p'], min_mass_iso_true ) ,syntCMD.loc[is_binary,mini_label+'_p'], RNuniform[is_binary,3] )
        #Interpolate extra columns
        for c in extra_columns:
            syntCMD[c+'_s'] = 0.0
            syntCMD.loc[is_binary,c+'_s'] = IsoInterpFun(isochrone,c,mini_label,syntCMD.loc[is_binary,mini_label+'_s'],sampled_incangles=syntCMD.loc[is_binary,'IncAngle'],inc_label=inc_label,inc_angles=inc_angles)
        #
        # Sample magnitudes
        #  
        from numpy import log10,interp
        #Differential reddening
        syntCMD['AV'] = av + dav*RNnormal[:,-1]
        #Iterate over bands
        counter = 0
        for band in band_list:
            #
            # Isochrone interpolation
            #
            #Interpolate magnitude for primary star
            syntCMD[band] = IsoInterpFun(isochrone,band,mini_label,syntCMD[mini_label+'_p'],sampled_incangles=syntCMD['IncAngle'],inc_label=inc_label,inc_angles=inc_angles)
            #Interpolate magnitude for secondary star
            mag_s = IsoInterpFun(isochrone,band,mini_label,syntCMD.loc[is_binary,mini_label+'_s'],sampled_incangles=syntCMD.loc[is_binary,'IncAngle'],inc_label=inc_label,inc_angles=inc_angles)
            #
            # CMD displacement
            #
            syntCMD[band] = DisplaceMagFun( syntCMD[band],dm,syntCMD['AV'],extinction_law_coeffs[band],rv,syntCMD[log_teff_label+'_p'] )
            mag_s = DisplaceMagFun( mag_s,dm,syntCMD.loc[is_binary,'AV'],extinction_law_coeffs[band],rv,syntCMD.loc[is_binary,log_teff_label+'_s'] )
            #
            # Add to primary
            #
            syntCMD.loc[is_binary, band] = -2.5*log10( 10**(-0.4*syntCMD.loc[is_binary, band]) + 10**(-0.4*mag_s) )
            #
            # Error addition
            #
            xerr, yerr = error_functions[counter]
            error = interp( syntCMD[band], xerr, yerr, left=yerr[0], right=yerr[-1] )
            syntCMD[band] += RNnormal[:,counter] * error
            #Advance counter
            counter += 1
        #
        # Stellar removal
        #
        syntCMD = syntCMD.loc[ RNuniform[:,4] < MISC.RemovalFunction(syntCMD[removal_band],keeping_prob_params[0],keeping_prob_params[1]) ].reset_index(drop=True)
        #
        # Add colors
        #
        for c in color_list:
            c1,c2 = c.split('-')
            syntCMD[c] = syntCMD[c1]-syntCMD[c2]
        #
        # Return
        #
        return syntCMD

class MCMCsampling:

    def logLikelihood(HistObs,HistSyn,Weights):
        #
        # Evaluates the log likelihood (based in Eq.10 from Tremmel+2013; https://ui.adsabs.harvard.edu/abs/2013ApJ...766...19T/abstract)
        #
        from numpy import sum as npsum
        from numpy import log
        from scipy.special import loggamma   
        def TremmelLike(Nclu,Nsyn): 
            return loggamma( 0.5+Nclu+Nsyn ) - ( 0.5+Nclu+Nsyn )*log(2) - loggamma(0.5+Nsyn) - loggamma( 1+Nclu ) 
        idx = HistObs + HistSyn > 0
        return npsum( TremmelLike(HistObs[idx],HistSyn[idx])*Weights[idx] ) + TremmelLike(0,0) * npsum(Weights[~idx])
    
    def logPriorSelection( option ):
        #
        # Selects a prior function based in option
        #
        if option == 'Box':
            return MISC.logBox
        elif option == 'Gaussian':
            return MISC.logGaussianTrunc
        elif option == 'LogNormal':
            return MISC.logNormTrunc
        elif option == 'Inverse':
            return MISC.logInverseX

class ChainAnalysis:

    def GetResults(project_name):
        #
        # Gets the MCMC samples and other relevant information from a project
        #
        path = 'projects/{}/'.format(project_name)
        #Checks if project exists
        from os.path import exists
        if not exists(path+'backend.h5'):
            print('No backend was found at {}'.format(path))
            from sys import exit
            exit()           
        #
        # Get backend
        #
        import shutil
        shutil.copyfile(path+'backend.h5', 
                path+'backendCopy.h5')
        #Read backend
        from emcee.backends import HDFBackend
        backend = HDFBackend(path+'/backendCopy.h5', read_only=True)
        #
        # Autocorrelation
        #
        from numpy import load
        autocorr_time = load(path+'autocorr_time.npy')
        #
        # User defined inputs
        #
        from pickle import load
        with open('{}/inputs.pkl'.format(path),'rb') as pkl_file: inputs = load(pkl_file)
        #
        # Cluster data
        #
        from astropy.io import fits
        from astropy.table import Table
        hdul = fits.open( path+'cluster_data.fits' )
        cluster_data = Table(hdul[1].data)
        hdul.close()
        #
        # Return
        #
        return backend,autocorr_time,inputs,cluster_data
    
    def Autocorrelation(autocorr_time,inputs):
        #
        # Checks the evolution of the aucorrelation time for each parameter
        #
        #Parameters
        from numpy import ceil
        nvar = autocorr_time.shape[-1]
        ncols = 4
        nrows = int(ceil(nvar/ncols))
        from numpy import arange
        iterations = arange( 0, (len(autocorr_time[:,0])-1)*100+1,100 )
        #Titles
        titles = [r'$\log_{10}{\rm age}$','[M/H]',r'$(m-M)_0$',r'$A_V$',r'$\delta A_V/A_V$',
                  r'$\mathcal{M}_{0,{\rm bin}}$',r'$k_{\rm bin}$',r'$m_{0,{\rm keep}}$',r'$k_{\rm keep}$']
        titles2 = [r'log_age','[M/H] ',r'(m-M)0',r'A_V  ',r'dA_V/A_V',
                  r'M0bin ',r'k_bin ',r'm_0keep',r'k_keep']
        if inputs['fit_RV'] == True:
            titles += [r'$R_V$']
            titles2 += [r'R_V']
        #Create figure
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots( nrows,ncols,figsize = (12,2*nrows), sharex=True,sharey=True, layout='constrained' )
        #Iterate over subplots
        for i in range(0,nvar):
            row = i//ncols
            col = i%ncols
            #1D autocorr
            autocorr_param = autocorr_time[:,i] 
            #Plot autocorrelation
            ax[row,col].plot( iterations, autocorr_param,c='k' , rasterized=True,zorder=-1)
            #Title
            ax[row,col].set_title(titles[i])
            #Labels
            if col == 0 : ax[row,col].set_ylabel('Autocorr. time')
            if row == nrows-1 : ax[row,col].set_xlabel('Iterations')
            #Chain lengh convergence
            idx = iterations/autocorr_param >= inputs['min_chain_lenght']+2
            ax[row,col].scatter( iterations[idx], autocorr_param[idx],marker='o',facecolor='tab:blue',edgecolor='none' , rasterized=True)
            #Variation convergence
            from numpy import diff
            idx = diff(autocorr_param[1:])/autocorr_param[1:-1] < inputs['max_autocorr_variation']
            ax[row,col].scatter( iterations[2:][idx], autocorr_param[2:][idx],marker='o',edgecolor='tab:orange',facecolor='none' , rasterized=True)
        for j in range(nvar,nrows*ncols):
            row = j//ncols
            col = j%ncols
            ax[row,col].axis('off')
        #
        # Interact
        #
        from numpy import max as npmax
        from numpy import min as npmin
        max_autocorr_time = npmax(autocorr_time[-1,:])
        min_autocorr_time = npmin(autocorr_time[-1,:])
        print('Total number of iterations: {}'.format(iterations[-1]))
        print('Final autocorrelation times:')
        for i in range(0,nvar):
            if max_autocorr_time == autocorr_time[-1,i]:
                print('\t {}:\t{:4g}\t(max. value)'.format(titles2[i],autocorr_time[-1,i]))
            elif min_autocorr_time == autocorr_time[-1,i]:
                print('\t {}:\t{:4g}\t(min. value)'.format(titles2[i],autocorr_time[-1,i]))
            else:
                print('\t {}:\t{:4g}'.format(titles2[i],autocorr_time[-1,i]))
        from numpy import floor
        print('Chain size: {:.4g} * max autocorrelation'.format(iterations[-1]/max_autocorr_time))
        print('Number of independent samples (after removing burn-in): {:.0f} iterations * {} walkers = {:.0f}'.format( floor((iterations[-1]/max_autocorr_time-2)),
                                                                                                inputs['walker_num'],
                                                                                                floor((iterations[-1]/max_autocorr_time-2))*inputs['walker_num']  ) )
        #
        # Return
        # 
        return fig
        
    def TracePlot(inputs,backend,n_walkers_show):
        #
        # Plot traces
        #
        #Get walkers
        walker_max = inputs['walker_num']
        if (n_walkers_show > walker_max)|(n_walkers_show<1) :
            print('Number of walkers to show must be between 1 and {}'.format(walker_max))
            from sys import exit
            exit()
        walker_index = list(range(0,n_walkers_show))
        # Get samples
        autocorr_time = backend.get_autocorr_time(tol=0)
        burnin = int( 2*max(autocorr_time) )
        thin = int(0.5*min(autocorr_time))
        samples = backend.get_chain() 
        samplesF = backend.get_chain(discard=burnin, thin=thin)
        binFvis = backend.get_blobs()['BinFvis']
        binFvisF = backend.get_blobs(discard=burnin, thin=thin)['BinFvis']
        logprob = backend.get_log_prob()
        logprobF = backend.get_log_prob(discard=burnin, thin=thin)
        #Iterations
        iterations = list(range(1,samples.shape[0]+1,1))
        iterationsF = list(range(1,samplesF.shape[0]+1,1))
        #Titles
        titles = [r'$\log_{10}{\rm age}$','[M/H]',r'$(m-M)_0$',r'$A_V$',r'$\delta A_V/A_V$',
                  r'$\mathcal{M}_{0,{\rm bin}}$',r'$k_{\rm bin}$',r'$m_{0,{\rm keep}}$',r'$k_{\rm keep}$']
        #Create figure
        nvar = samples.shape[-1]
        if inputs['fit_RV'] == True:
            titles += [r'$R_V$']
        import matplotlib.pyplot as plt
        fig,ax = plt.subplots(  nvar+1+1 ,2,figsize=(10,1*(nvar+1+1)), layout='constrained' )
        #Plot sample function
        def Plot(ax,x,array,walkers,label):
            for w in walkers:
                ax.plot( x, array[:,w], rasterized=True )
            from numpy import nanmean,nanstd
            mean = nanmean(array,axis=1)
            std = nanstd(array,axis=1)
            ax.plot( x, mean  ,rasterized=True ,c='k' )
            ylim = ax.get_ylim()
            ax.fill_between(x,mean-std,mean+std, facecolor='tab:gray',edgecolor='none',zorder=-1,alpha=0.5 ,rasterized=True )
            ax.set_ylim(ylim)
            ax.set_ylabel(label)
        for i in range(0,nvar):
            if i < 5:
                ii = i
            else:
                ii = i+1
            Plot(ax[ii,0],iterations,samples[:,:,i],walker_index,titles[i])
            Plot(ax[ii,1],iterationsF,samplesF[:,:,i],walker_index,'')
        Plot(ax[5,0],iterations,binFvis[:,:],walker_index,r'$f_{\rm bin,vis}$')
        Plot(ax[5,1],iterationsF,binFvisF[:,:],walker_index,'')
        Plot(ax[-1,0],iterations,logprob[:,:],walker_index,r'$\ln P$')
        Plot(ax[-1,1],iterationsF,logprobF[:,:],walker_index,'')
        #Details
        for i in range(0,nvar+1):
            for j in (0,1):
                ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
                if i<nvar+1:
                    ax[i,j].set_xlim(ax[-1,j].get_xlim())
                    ax[i,j].set_xticklabels([])
                else:
                    ax[i,j].set_xlabel('Iterations')
            ylim = ax[i,0].get_ylim()
            ax[i,0].scatter( int( 2*max(autocorr_time) ), ylim[1],marker='v',edgecolor='k',facecolor='tab:red' ,s=200,zorder=5)
            ax[i,0].scatter( int( 2*max(autocorr_time) ), ylim[0],marker='^',edgecolor='k',facecolor='tab:red' ,s=200,zorder=5)
            ax[i,0].set_ylim(ylim)
        ax[0,0].set_title('Full sample')
        ax[0,1].set_title('Filtered sample')
        #
        # Return
        #
        return fig
    
    def Corner(inputs,backend,cluster_data,distance_as,age_as,cmdx,cmdy,cmdxlabel,cmdylabel,color='tab:blue',title=''):
        #
        # Corner plot and parameter determination
        #
        #Get the samples
        autocorr_time = backend.get_autocorr_time(tol=0)
        burnin = int( 2*max(autocorr_time) )
        thin = int(0.5*min(autocorr_time))
        samples_original = backend.get_chain(discard=burnin, thin=thin, flat=True)
        binFvis = backend.get_blobs(discard=burnin, thin=thin, flat=True)['BinFvis']
        dAV = backend.get_blobs(discard=burnin, thin=thin, flat=True)['dAV']
        from numpy import nan
        binFvis[:10] = nan
        #Append binary fraction
        from numpy import zeros
        samples_expanded = zeros( [samples_original.shape[0],samples_original.shape[1]+1] ) 
        samples_expanded[:,:4] = samples_original[:,:4]
        samples_expanded[:,4] = dAV
        samples_expanded[:,5] = binFvis
        samples_expanded[:,6:] = samples_original[:,5:]
        #Titles
        titles = [r'$\log_{10}{\rm age}$','[M/H]',r'$(m-M)_0$',r'$A_V$',r'$\delta A_V$',
                   r'$f_{{\rm bin,vis}}$',
                  r'$\mathcal{M}_{0,{\rm bin}}$',r'$k_{\rm bin}$',r'$m_{0,{\rm keep}}$',r'$k_{\rm keep}$']
        titles2 = [r'log_age','[M/H] ',r'(m-M)0',r'A_V ','dA_V' , 'BinFvis',
                  r'M0bin ',r'k_bin ',r'm_0keep',r'k_keep']
        if inputs['fit_RV'] == True:
            titles += [r'$R_V$']
            titles2 += [r'R_V']
        #Priors
        from numpy import inf
        priors = [MCMCsampling.logPriorSelection(inputs[par+'_prior'][0]) for par in ('logage','mh','dm','av') ]
        priors += [ MISC.logBox ]
        priors += [ MISC.logBox ]
        priors += [ MISC.logGaussianTrunc ]*4
        prior_params = [ inputs[par+'_prior'][1:] for par in ('logage','mh','dm','av') ]
        prior_params += [ [0,1] ]
        prior_params += [ [0,1] ]
        prior_params += [ [ inputs['binary_function_params'][0] , inputs['binary_function_err'][0] , 0, inf ] ]
        prior_params += [ [ inputs['binary_function_params'][1] , inputs['binary_function_err'][1] , 0, inf ] ]
        prior_params += [ [ inputs['removal_function_params'][0], inputs['removal_function_error'][0] , 0, inf ] ]
        prior_params += [ [ inputs['removal_function_params'][1], inputs['removal_function_error'][1] , 0, inf ] ]
        if inputs['fit_RV'] == True:
            priors += [ MCMCsampling.logPriorSelection(inputs['rv_prior'][0]) ]
            prior_params += [ inputs['rv_prior'][1:] ]
        #Modify parameters according to user choice
        from numpy import copy
        samples = copy(samples_expanded)
        if age_as == 'Gyr':
            samples[:,0] = 10**(samples[:,0]-9)
            titles[0] = r'Age (Gyr)'
            titles2[0] = r'age_gyr'
        if age_as == 'Myr':
            samples[:,0] = 10**(samples[:,0]-6)
            titles[0] = r'Age (Myr)'
            titles2[0] = r'age_myr'
        if distance_as == 'kpc':
            samples[:,2] = 10**( 1+samples[:,2]/5 -3 )
            titles[2] = r'$d$ (kpc)'
            titles2[2] = r'd_kpc'
        if distance_as == 'pc':
            samples[:,2] = 10**( 1+samples[:,2]/5 )
            titles[2] = r'$d$ (pc)'
            titles2[2] = r'd_pc'
        #
        # Bin and fit 1D posterior
        #
        def CountDecimals(number):
            #Count decimals
            from numpy import floor
            decimals = str(number - floor(number) ).split('.')[-1] 
            decnum = 0
            for d in decimals:
                if d == '0': 
                    decnum+=1
                else:
                    break
            return decnum
        def SkewNorm(x,a,loc,scale,norm):
            from scipy.stats import skewnorm
            return norm*skewnorm.pdf(x,a, loc, scale)
        def SkewNormParams(a,loc,scale):
            from numpy import pi,sign,exp,absolute
            #Useful parameters
            delta = a/(1+a**2)**0.5
            muz = (2/pi)**0.5*delta
            deltaz = (1-muz**2)**0.5
            skew = 0.5*(4-pi) * muz**3 / ( 1 - muz**2 )**1.5
            m0 = muz - 0.5*skew*deltaz - 0.5 * sign(a) * exp( -2*pi/absolute(a) )
            #Mode
            mode = loc + scale*m0
            #Standard deviation
            std = (scale**2*(1-muz**2))**0.5
            #Return
            return mode, std
        def Posterior1Dfit(counts,center,samples):
            from numpy import inf,median,std
            from scipy.optimize import curve_fit
            popt,_ = curve_fit( SkewNorm, center, counts,
                                    p0 = [0,median(samples),std(samples),1],
                                    bounds = ( [-inf,-inf,-inf,0], [inf,inf,inf,1] ) )
            return popt
        def Posterior1D(samples):
            #Histogram
            from astropy.stats import histogram
            #Try to fit with different binnings
            for binning in ['knuth','scott','freedman']:
                try:
                    #Histogram evaluation
                    counts,edges = histogram( samples, bins=binning,density=True )
                    center = [(edges[i+1]+edges[i])*0.5 for i in range(0,len(counts))]
                    #Fit SKN distribution
                    params = Posterior1Dfit(counts,center,samples)
                    good_fit = True
                except:
                    good_fit = False
                if good_fit: break
            if not good_fit:
                from numpy import median, std
                _,edges = histogram( samples, bins='knuth',density=True )
                params = [ 0, median(samples), std(samples), 1 ]
            #Return
            return params, edges, good_fit
        #Get age and mh list
        _,mh_list,_,age_list = MISC.GetAgeMetList( inputs['grid_path'] )
        from numpy import array
        if age_as == 'Gyr':
            age_list = 10**(array(age_list)-9)
        if age_as == 'Myr':
            age_list = 10**(array(age_list)-6)
        #Fit 1D parameters
        from numpy import isfinite
        nvar = samples.shape[-1]
        params = []
        edges = []
        modes = []
        stds = []
        fit_success = []
        print('Param.\t Value\t Error\t Fit successful?')
        for i in range(0,nvar):
            #Fit
            idx = isfinite(samples[:,i])
            p,e,fs = Posterior1D(samples[idx,i])
            params += [p]
            edges += [e]
            #Get parameters
            m,s = SkewNormParams(*p[:-1])
            if fs:
                #Check for limits
                if (i==0) & (m<min(age_list)):
                    m = min(age_list)
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (fitted value < isochrone grid minimum age, using this value instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
                elif (i==0) & (m>max(age_list)):
                    m = max(age_list)
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (fitted value > isochrone grid maximum age, using this value instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
                elif (i==1) & (m<min(mh_list)):
                    m = min(mh_list)
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (fitted value < isochrone grid minimum metallicity, using this value instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
                elif (i==1) & (m>max(mh_list)):
                    m = max(mh_list)
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (fitted value > isochrone grid maximum metallicity, using this value instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
                elif (i in [3,4,5,6]) & (m<0):
                    m = +0
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (fitted value <0, using 0 instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
                else:
                    print('{}\t {:.{prec}f}\t {:.{prec}f}\t {}'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
            else: 
                print('{}\t {:.{prec}f}\t {:.{prec}f}\t {} (using median and standard deviation instead)'.format(titles2[i],m,s,fs,prec=CountDecimals(s)+1))
            #Append
            modes += [m]
            stds += [s]
            fit_success += [fs]
        #Create figure
        import matplotlib.pyplot as plt
        #fig,ax = plt.subplots( nvar,nvar,figsize=(9,9))
        fig = plt.figure(figsize=(9,9))#fig,ax = plt.subplots( nvar,nvar,figsize=(9,9))
        gs = fig.add_gridspec(nvar,nvar)
        axcorner = []
        small,medium,large = Plotting.PlotConfig()
        #Iterate over subplots
        from numpy import linspace,exp,log10
        from matplotlib.ticker import AutoMinorLocator
        for i in range(0,nvar):
            for j in range(0,nvar):
                #Empty frames
                #if i < j: ax[i,j].axis('off')
                #Same frame
                if i==j:
                    ax = fig.add_subplot(gs[i,j])
                    h = ax.hist(samples[:,i],bins = edges[i],histtype='stepfilled',alpha=0.5,color='tab:gray',density=True,zorder=-1,rasterized=True)
                    x = linspace(edges[i][0],edges[i][-1],1000)
                    #Check for possibilities
                    if (i == 0)&(age_as=='Gyr'):
                        xp = log10(x)+9
                    elif (i == 0)&(age_as=='Myr'):
                        xp = log10(x)+6
                    elif (i == 2)&(distance_as=='kpc'):
                        xp = 5*log10(x*1000)-5
                    elif (i == 2)&(distance_as=='pc'):
                        xp = 5*log10(x)-5
                    else:
                        xp = x
                    #Prior
                    if i not in [4,5]:
                        yp = exp([ priors[i](xx,prior_params[i]) for xx in xp])
                        yp = yp/max(yp)*max(h[0])
                        ax.plot(x,yp,c='k',ls=':',zorder=2)
                    #Posterior
                    yp = SkewNorm(x,*params[i])
                    yp = yp/max(yp)*max(h[0])
                    if fit_success[i]:
                        ax.plot(x,yp,c=color,ls='-',lw=2,zorder=1)
                    else:
                        ax.plot(x,yp,c=color,ls='--',lw=2,zorder=1)
                    #Details
                    ax.set_xlim(edges[i][0],edges[i][-1])
                if i > j:
                    ax = fig.add_subplot(gs[i,j])
                    #Different frame
                    h = ax.hist2d(samples[:,j],samples[:,i],bins=(edges[j],edges[i]),cmap='binary',rasterized=True)
                    #ax[i,j].contour(h[0].transpose(),extent=[edges[j][0],edges[j][-1],edges[i][0],edges[i][-1]],cmap = plt.cm.Blues_r,linewidths=1,levels=2)
                    #Details
                    ax.set_xlim(edges[j][0],edges[j][-1])
                    ax.set_ylim(edges[i][0],edges[i][-1])
                #Labels
                if i == nvar-1:
                    ax.set_xlabel( titles[j] )
                if (j == 0)&(i>0):
                    ax.set_ylabel( titles[i] )
                ax.xaxis.set_minor_locator(AutoMinorLocator())
                ax.yaxis.set_minor_locator(AutoMinorLocator())
                ax.tick_params(axis='both',which='both',direction='in',right=True,top=True)
            #Ticks
            #@for i in range(0,nvar):
            #    for j in range(0,nvar):
                if i < nvar-1: 
                    ax.set_xticklabels([])
                else: 
                    ax.tick_params(axis='x', labelrotation=45)
                if j > 0 : 
                    ax.set_yticklabels([]) 
                else:
                    ax.tick_params(axis='y', labelrotation=45)
                          
        #Adjust
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.1,wspace=0.1)
        #
        # Results
        #
        from pandas import DataFrame
        results = DataFrame({'parameter':[t.replace(' ','') for t in titles2],
                             'value':modes,
                            'error':stds,
                            'a': [ p[0] for p in params],
                            'loc': [ p[1] for p in params],
                            'scale':[ p[2] for p in params],
                            'val_min':[ e[0] for e in edges ],
                            'val_max':[ e[-1] for e in edges ],
                            'n_bins':[  len(e)-1 for e in edges ] })
        #
        # Build CMDs
        #
        #Get age
        logage = results.at[0,'value']
        from numpy import log10
        if age_as=='Gyr': logage = log10(logage)+9
        elif age_as=='Myr':logage = log10(logage)+6
        #Get distance modulus
        dm = results.at[2,'value']
        if distance_as=='kpc': dm = 5*log10(dm*1000)-5
        if distance_as=='pc': dm = 5*log10(dm)-5
        #Get other parameters
        mh = results.at[1,'value']
        av = results.at[3,'value']
        dav = results.at[4,'value']
        binfun1 = results.at[6,'value']
        binfun2 = results.at[7,'value']
        keepfun1 = results.at[8,'value']
        keepfun2 = results.at[9,'value']
        if inputs['fit_RV']:
            rv = results.at[len(results)-1,'value']
        else:
            rv = inputs['RV_value']
        # Get isochrone
        _,mh_list,_,age_list = MISC.GetAgeMetList( inputs['grid_path'] )
        mh = MISC.Round_to_Ref(mh,mh_list)
        logage = MISC.Round_to_Ref(logage,age_list)
        #Filename
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
        #Bands
        band_list_iso = inputs['band_list_iso']
        band_num = len(band_list_iso)
        color_list_iso = inputs['color_fit_iso']
        mag_list_iso = inputs['mag_fit_iso']
        iso_fit_columns = color_list_iso + mag_list_iso
        # Import isochrone
        from pandas import read_csv
        isochrone = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #Displace isochrone
        #for i in range(0,band_num): isochrone[ band_list_iso[i] ] += dm + av * ( inputs['extinction_coeffs'][0][i] + inputs['extinction_coeffs'][1][i]/inputs['RV_value']  )
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        # Synthetic CMD
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'], band_num)
        syntCMD = SyntheticCMD.GenerateSyntCMD(isochrone,dm,av,rv,dav,
                                                RNuniform,RNnormal,IsoInterpFun,
                                                extinction_law_coeffs,DisplaceMagFun,
                                                inputs['log_effective_temperature'],
                                                inputs['phot_lim'], inputs['band_for_removal_iso'],
                                                inputs['initial_mass_iso'],
                                                [binfun1,binfun2],inputs['binary_min_mass_fraction'],
                                                band_list_iso,color_list_iso,
                                                inputs['error_functions'],
                                                [keepfun1,keepfun2],
                                                inputs['inclination'],inputs['inc_angles'],
                                                [inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        # Alter cluster data
        iso2obs = {v: k for k, v in inputs['bands_obs_iso'].items()}
        for k in iso2obs.keys():
            cluster_data[k] = cluster_data[iso2obs[k]]
        for c in color_list_iso:
            c1,c2 = c.split('-')
            cluster_data[c] = cluster_data[c1]-cluster_data[c2]
        #
        # CMDs
        #
        ax1 = fig.add_subplot(gs[1:int(nvar/2)-1,-4:-2])
        ax2 = fig.add_subplot(gs[1:int(nvar/2)-1,-2:])
        #
        syntCMDplot = syntCMD.loc[syntCMD[inputs['band_for_removal_iso']]<inputs['phot_lim']].reset_index(drop=True).sample(len(cluster_data),random_state=1,replace=False)
        #
        ax1.scatter( cluster_data[cmdx],cluster_data[cmdy],marker='o',facecolor='white',edgecolor='tab:gray',label='Obs.',rasterized=True ,s=10)
        ax1.scatter( syntCMDplot[cmdx],syntCMDplot[cmdy],marker='D',facecolor=color,edgecolor='none',label='Synt.' ,rasterized=True ,s=10)
        ax2.scatter( syntCMDplot[cmdx],syntCMDplot[cmdy],marker='D',facecolor=color,edgecolor='none',label='Synt.' ,rasterized=True ,s=10)
        ax2.scatter( cluster_data[cmdx],cluster_data[cmdy],marker='o',facecolor='white',edgecolor='tab:gray',label='Obs.' ,rasterized=True ,s=10)
        xlim = ax1.get_xlim()
        ylim = ax1.get_ylim()
        #
        for band in inputs['band_list']:
            band_iso = inputs['bands_obs_iso'][band]
            isochrone[band_iso] = DisplaceMagFun( isochrone[band_iso],dm,av, extinction_law_coeffs[band_iso], rv, isochrone[inputs['log_effective_temperature']] )
        for c in color_list_iso:
            c1,c2 = c.split('-')
            isochrone[c] = isochrone[c1]-isochrone[c2]
        iso = isochrone.loc[isochrone[inputs['band_for_removal_iso']]<inputs['phot_lim'] ]
        for ax in (ax1,ax2):
            Plotting.Isochrone(ax,['k','-',1],iso,cmdx,cmdy,rotation= inputs['inclination']!=None ,inclination=inputs['inclination'])
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            if '-' not in cmdx: ax.invert_xaxis()
            if '-' not in cmdy: ax.invert_yaxis()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.tick_params(axis='both',which='both',direction='in',right=True,top=True)
            ax.set_xlabel(cmdxlabel)
        ax1.set_ylabel(cmdylabel)
        ax2.set_yticklabels([])
        #
        # Legend
        #
        axleg = fig.add_subplot(gs[int(nvar/2),-2:])
        axleg.scatter( [],[],marker='o',facecolor='white',edgecolor='tab:gray',label='Obs.',rasterized=True,lw=2 ,s=100)
        axleg.scatter( [],[],marker='D',facecolor=color,edgecolor='none',label='Synt.' ,rasterized=True ,s=100)
        axleg.legend(loc='center right')
        axleg.axis('off')
        #
        # Title
        #
        axt = fig.add_subplot(gs[0,1:-4])
        axt.axis('off')
        axt.set_xlim(-1,1)
        axt.set_ylim(-1,1)
        axt.text(0,0,title,fontsize=large,fontweight='bold')
        #
        # Save
        #
        filename = 'projects/{}/results.csv'.format(inputs['project_name'])
        results.to_csv(filename) 
        print('  *Results were saved into {}'.format(filename))
        # 
        fig.savefig('projects/{0}/corner_{0}.pdf'.format(inputs['project_name']),format='pdf',dpi=300)
        syntCMD.to_csv('projects/'+inputs['project_name']+'/synt_sample.csv')
        isochrone.to_csv('projects/'+inputs['project_name']+'/iso.csv')
        #
        # Return
        #
        return fig, results
        

    def ComparisonOverview(inputs,results,cluster_data,distance_as,age_as):
        #
        # Do a general comparison between the best-fit and the observations
        #
        #Get age
        logage = results.at[0,'value']
        from numpy import log10
        if age_as=='Gyr': logage = log10(logage)+9
        elif age_as=='Myr':logage = log10(logage)-6
        #Get distance modulus
        dm = results.at[2,'value']
        if distance_as=='kpc': dm = 5*log10(dm*1000)-5
        if distance_as=='pc': dm = 5*log10(dm)-5
        #Get other parameters
        mh = results.at[1,'value']
        av = results.at[3,'value']
        dav = results.at[4,'value']
        binfun1 = results.at[6,'value']
        binfun2 = results.at[7,'value']
        keepfun1 = results.at[8,'value']
        keepfun2 = results.at[9,'value']
        if inputs['fit_RV']:
            rv = results.at[len(results)-1,'value']
        else:
            rv = inputs['RV_value']
        #
        # Get isochrone
        #
        _,mh_list,_,age_list = MISC.GetAgeMetList( inputs['grid_path'] )
        mh = MISC.Round_to_Ref(mh,mh_list)
        logage = MISC.Round_to_Ref(logage,age_list)
        #Filename
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
        #Bands
        band_list_iso = inputs['band_list_iso']
        band_num = len(band_list_iso)
        color_list_iso = inputs['color_fit_iso']
        mag_list_iso = inputs['mag_fit_iso']
        iso_fit_columns = color_list_iso + mag_list_iso
        # Import isochrone
        from pandas import read_csv
        isochrone = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #Displace isochrone
        #for i in range(0,band_num): isochrone[ band_list_iso[i] ] += dm + av * ( inputs['extinction_coeffs'][0][i] + inputs['extinction_coeffs'][1][i]/inputs['RV_value']  )
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        #
        # Synthetic CMD
        #
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'], band_num)
        syntCMD = SyntheticCMD.GenerateSyntCMD(isochrone,dm,av,rv,dav,
                                               RNuniform,RNnormal,IsoInterpFun,
                                               extinction_law_coeffs,DisplaceMagFun,
                                               inputs['log_effective_temperature'],
                                                inputs['phot_lim'], inputs['band_for_removal_iso'],
                                                inputs['initial_mass_iso'],
                                                [binfun1,binfun2],inputs['binary_min_mass_fraction'],
                                                band_list_iso,color_list_iso,
                                                inputs['error_functions'],
                                                [keepfun1,keepfun2],
                                                inputs['inclination'],inputs['inc_angles'],
                                                [inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])
        #
        # Alter cluster data
        #
        iso2obs = {v: k for k, v in inputs['bands_obs_iso'].items()}
        for k in iso2obs.keys():
            cluster_data[k] = cluster_data[iso2obs[k]]
        for c in color_list_iso:
            c1,c2 = c.split('-')
            cluster_data[c] = cluster_data[c1]-cluster_data[c2]
        #
        # Figure
        #   
        from numpy import linspace
        coltypes = ['col']*len(color_list_iso) + ['mag']*len(mag_list_iso)
        syntCMDplot = syntCMD.loc[syntCMD[inputs['band_for_removal_iso']]<inputs['phot_lim']].reset_index(drop=True).sample(len(cluster_data),random_state=1,replace=False)
        fig,ax = Plotting.CornerVariablesDouble( iso_fit_columns, coltypes, [cluster_data,syntCMDplot], 
                                                [ ['o', 10, 'white', 'tab:blue', 1] , ['D', 10, 'tab:orange', 'none', 1] ],
                                                [ ['stepfilled','','tab:blue', 'none', 0.5 ],['bar','xx','none', 'tab:orange', 1 ] ],
                                                [ linspace( inputs['bin_range'][i][0],inputs['bin_range'][i][1],inputs['bin_number'][i] ) for i in range(0,len(coltypes))])
        #Legend
        ax[-1,0].scatter([],[],marker='o',facecolor='white',edgecolor='tab:blue',label='Obs.')
        ax[-1,0].scatter([],[],marker='D',facecolor='tab:orange',edgecolor='none',label='Synt.')
        ax[-1,0].legend()
        #Isochrone
        iso = isochrone.loc[isochrone[inputs['band_for_removal_iso']]<inputs['phot_lim'] ]
        for band in inputs['band_list']:
            band_iso = inputs['bands_obs_iso'][band]
            iso[band_iso] = DisplaceMagFun( iso[band_iso],dm,av, extinction_law_coeffs[band_iso], rv, iso[inputs['log_effective_temperature']] )
        for c in color_list_iso:
            c1,c2 = c.split('-')
            iso[c] = iso[c1]-iso[c2]
        for i in range(0,len(iso_fit_columns)):
            for j in range(0,len(iso_fit_columns)):
                if i != j:
                    x = iso_fit_columns[j]
                    y = iso_fit_columns[i]
                    xlim = ax[i,j].get_xlim()
                    ylim = ax[i,j].get_ylim()
                    Plotting.Isochrone(ax[i,j],['k','-',1],iso,x,y,rotation= inputs['inclination']!=None ,inclination=inputs['inclination'])
                    ax[i,j].set_xlim(xlim)
                    ax[i,j].set_ylim(ylim)
        #
        # Return
        #
        return fig, syntCMD,iso
    
    def ComparisonDetail(inputs,cluster_data,syntCMD,isochrone,results,xdata,ydata,xiso,yiso):
        #
        # Plots a more detailed comparison
        #
        #Filter models
        syntCMDplot = syntCMD.loc[syntCMD[inputs['band_for_removal_iso']]<inputs['phot_lim']].reset_index(drop=True).sample(len(cluster_data),random_state=1,replace=False)
        iso = isochrone.loc[isochrone[inputs['band_for_removal_iso']]<inputs['phot_lim'] ]
        #Create figure
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator
        fig = plt.figure(figsize=(12,6),layout='constrained')
        gs = fig.add_gridspec(2,3,width_ratios=(1,1,2))
        #
        # CMDs
        #
        ax = [fig.add_subplot(gs[:,0]),fig.add_subplot(gs[:,1])]
        ax[0].scatter( cluster_data[xdata],cluster_data[ydata],marker='o',facecolor='white',edgecolor='tab:blue',label='Obs.',rasterized=True )
        ax[0].scatter( syntCMDplot[xiso],syntCMDplot[yiso],marker='o',facecolor='tab:orange',edgecolor='none',label='Synt.' ,rasterized=True )
        ax[1].scatter( syntCMDplot[xiso],syntCMDplot[yiso],marker='D',facecolor='tab:orange',edgecolor='none',label='Synt.' ,rasterized=True )
        ax[1].scatter( cluster_data[xdata],cluster_data[ydata],marker='o',facecolor='white',edgecolor='tab:blue',label='Obs.' ,rasterized=True )
        for i in (0,1):
            Plotting.Isochrone(ax[i],['k','-',1],iso,xiso,yiso,rotation= inputs['inclination']!=None ,inclination=inputs['inclination'])
            ax[i].xaxis.set_minor_locator(AutoMinorLocator())
            ax[i].yaxis.set_minor_locator(AutoMinorLocator())
            if '-' not in xdata: ax[i].invert_xaxis()
            if '-' not in ydata: ax[i].invert_yaxis()
            ax[i].set_xlabel(xdata)
        ax[0].set_ylabel(ydata)
        ax[0].plot([],[],c='k',lw=1,label='Isoc.')
        ax[0].legend()
        #
        # Removal
        #
        ax = fig.add_subplot(gs[1,2])
        #Parameters
        band_list_iso = inputs['band_list_iso']
        band_num = len(band_list_iso)
        color_list_iso = inputs['color_fit_iso']
        #
        dm = results.at[2,'value']
        #Get other parameters
        av = results.at[3,'value']
        dav = results.at[4,'value']
        if inputs['fit_RV']:
            rv = results.at[len(results)-1,'value']
        else:
            rv = inputs['RV_value']
        
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        binfun1 = results.at[6,'value']
        binfun2 = results.at[7,'value']
        #
        from pandas import read_csv
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        from numpy import inf
        #Complete population
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'], band_num)
        syntCMDcomp = SyntheticCMD.GenerateSyntCMD(isochrone,dm,av,rv,dav,
                                               RNuniform,RNnormal,IsoInterpFun,
                                               extinction_law_coeffs,DisplaceMagFun,
                                               inputs['log_effective_temperature'],
                                                inputs['phot_lim'], inputs['band_for_removal_iso'],
                                                inputs['initial_mass_iso'],
                                                [binfun1,binfun2],inputs['binary_min_mass_fraction'],
                                                band_list_iso,color_list_iso,
                                                inputs['error_functions'],
                                                [ inputs['phot_lim']+1, inf],
                                                inputs['inclination'],inputs['inc_angles'],
                                                [inputs['log_effective_temperature']]+inputs['additional_stellar_parameters'])

        #Plot
        mag = inputs['band_for_removal_iso']
        from astropy.visualization import hist
        from numpy import ones
        #Observed
        hobs = hist( cluster_data[mag],bins='knuth',ax=ax,edgecolor='none',facecolor='tab:blue',alpha=0.5,label='Obs.')
        #Complete
        hist( syntCMDcomp[mag] , bins = hobs[1], ax=ax,  histtype='step', facecolor='none',edgecolor='tab:orange', 
                ls = '--',lw=3,
                weights = ones(len(syntCMDcomp))* sum(hobs[0])/(sum( syntCMD[mag] < hobs[1][-1] )) ,label='Synt. (complete)')
        #After removal
        hist( syntCMD[mag] , bins = hobs[1], ax=ax,  histtype='step', facecolor='none',edgecolor='tab:orange', hatch='xx',
                           weights = ones(len(syntCMD))* sum(hobs[0])/(sum( syntCMD[mag] < hobs[1][-1] )) , label='Synt. (after removal)')
        ax.legend(loc='center right')
        #Function
        from numpy import linspace
        x = linspace( hobs[1][0], hobs[1][-1], 1000 )
        y = MISC.RemovalFunction(x,results.at[8,'value'],results.at[9,'value'])
        ylow = MISC.RemovalFunction(x,results.at[8,'value']-results.at[9,'error'],max([results.at[9,'value']-results.at[9,'error'],0]))
        yup = MISC.RemovalFunction(x,results.at[8,'value']+results.at[9,'error'],results.at[9,'value']+results.at[9,'error'])
        axt = ax.twinx()
        axt.plot(x,y,c='k')
        axt.plot(x,ylow,c='k',ls=':')
        axt.plot(x,yup,c='k',ls=':')
        #Details
        ax.invert_xaxis()
        ax.set_xlabel(mag)
        ax.set_ylabel('Number of stars (histograms)')
        axt.set_ylabel('Keep prob (line)')
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        axt.yaxis.set_minor_locator(AutoMinorLocator())
        ax.set_title('Stellar removal')
        #
        # Binaries
        #
        ax = fig.add_subplot(gs[0,2])
        #Filter CMD
        syntCMDbin = syntCMD.loc[syntCMD[inputs['band_for_removal_iso']]<inputs['phot_lim']].reset_index(drop=True)
        #Binning
        mass_label = inputs['initial_mass_iso']
        from astropy.stats import knuth_bin_width
        _,mass_bins = knuth_bin_width(syntCMDplot[mass_label+'_p'],return_bins=True)
        #Binary fractions
        syntCMDbin['IsBin'] = syntCMDbin[mass_label+'_s'] > 0
        mass_mean = [ (mass_bins[i]+mass_bins[i+1])*0.5 for i in range(0,len(mass_bins)-1) ]
        binf_mean = []
        for i in range(0,len(mass_mean)):
            slice =  syntCMDbin.loc[ (syntCMDbin[mass_label+'_p']>=mass_bins[i])&(syntCMDbin[mass_label+'_p']<mass_bins[i+1]) ]  
            binf_mean += [ slice['IsBin'].sum()/len(slice) ]
        ax.scatter(mass_mean,binf_mean,edgecolor='tab:green',facecolor='white',marker='D', rasterized=True)
        x = linspace(max([0.5*mass_bins[0],0.1]),2*mass_bins[-1],1000)
        y = MISC.BinaryFunction(x,binfun1,binfun2) 
        yup = MISC.BinaryFunction(x,binfun1+results.at[6,'error'],binfun2+results.at[7,'error']) 
        ylow = MISC.BinaryFunction(x,binfun1-results.at[6,'error'],binfun2-results.at[7,'error']) 
        ax.plot(x,y,zorder=-1,c='tab:green',label='Obtained')
        ax.plot(x,yup,zorder=-1,c='tab:green',ls=':')
        ax.plot(x,ylow,zorder=-1,c='tab:green',ls=':')
        y = MISC.BinaryFunction(x,inputs['binary_function_params'][0],inputs['binary_function_params'][1]) 
        ax.plot(x,y,zorder=-1,c='k',ls='--',label='Offner+2023')
        ax.legend()
        #Details
        ax.set_xlabel(r'Primary star initial mass ($M_\odot$)')
        ax.set_ylabel(r'Binary fraction')
        ax.set_title('Binary distribution')



        '''
        #Second: binaries
        syntCMDbin['IsBin'] = syntCMDbin[mini_label+'_s'] > 0
        mass_mean = [ (h[1][i]+h[1][i+1])*0.5 for i in range(0,len(h[1])-1) ]
        binf_mean = []
        for i in range(0,len(h[1])-1):
            slice =  syntCMDbin.loc[ (syntCMDbin[mini_label+'_p']>=h[1][i])&(syntCMDbin[mini_label+'_p']<h[1][i+1]) ]  
            binf_mean += [ slice['IsBin'].sum()/len(slice) ]
        from numpy import ceil, floor
        m = linspace(max([floor(m[0]),iso[mini_label].min()]),ceil(m[-1]))
        binf = MISC.BinaryFunction(m,binary_prob_params[0],binary_prob_params[1]) 
        ax[1].scatter(mass_mean,binf_mean,label='Sampled (before removal)',edgecolor='tab:orange',facecolor='none' , rasterized=True)
        ax[1].plot(m,binf,c='k',label='Offner et al., 2023')
        ax[1].legend()
        ax[1].set_xlabel(r'Primary star mass ($M_\odot$)')
        ax[1].set_ylabel(r'Binary fraction')
        '''

class StellarParameters:

    def ImportResults(project_name):
        from os.path import exists
        from pandas import read_csv
        from pickle import load
        from astropy.io import fits
        from astropy.table import Table
        import shutil
        #Path to files
        path = 'projects/{}'.format(project_name)
        #Check if exists
        if exists(path):
            #Open inputs
            with open(path+'/inputs.pkl','rb') as pkl_file: inputs = load(pkl_file)
            #Open results
            results = read_csv( path + '/results.csv', sep=',',index_col=0 )
            #Open catalog
            hdul = fits.open( path + '/cluster_data.fits', sep=',' ) 
            catalog = Table(hdul[1].data).to_pandas()
            hdul.close()
        #If not, warn
        else:
            print('Project not found! Check again...')
            import sys
            sys.exit()
        #Remove spourious rows
        results = results.loc[ results['parameter'] != 'BinFvis' ].reset_index(drop=True)
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        #Parameter list
        parameters = results['parameter'].to_list()
        #Create figure
        from numpy import ceil
        ncols = 4
        nrows = int(ceil(len(parameters)/ncols))
        fig,ax = plt.subplots( nrows, ncols, layout='constrained', figsize=(10,2*nrows) )
        #Iterate over parameter
        from numpy import argwhere,linspace
        from scipy.stats import skewnorm
        for i in range(0,len(parameters)):
            p = parameters[i]
            a = results.at[ i , 'a' ]
            loc = results.at[ i , 'loc' ]
            scale = results.at[ i , 'scale' ]
            res = results.at[ i , 'value' ]
            err = results.at[ i , 'error' ]
            #Sample
            x = linspace( res-5*err, res+5*err, 1000 )
            prob = skewnorm.pdf( x, a = a, loc = loc, scale = scale )
            #Plot
            row = i//ncols
            col = i%ncols
            ax[row,col].plot(x,prob)
            #Label
            ax[row,col].set_xlabel(p)
            ax[row,col].set_ylabel('Prob.')
        #
        # Return
        #
        return fig,inputs, results, catalog

    def SampleSolutions(results,inputs,Nsolutions,seed=1):
        #
        # Initial sampling 
        #
        from pandas import DataFrame
        results_sampled = DataFrame()
        from scipy.stats import skewnorm
        for i in range(0,len(results)):
            results_sampled[results.at[i,'parameter']] = skewnorm.rvs( a = results.at[i,'a'], 
                                                                    loc = results.at[i,'loc'], 
                                                                    scale = results.at[i,'scale'],
                                                                    size = Nsolutions, random_state=seed+i )
        #
        # Define limits
        #
        from numpy import inf
        limits = {
            '[M/H]' : inputs['mh_lims'] ,
            'logAge' : inputs['log_age_lims'],
            '(m-M)0' : [ -5,inf ] ,
            'A_V' : [ 0,inf ] ,
            'dA_V' : [ 0,inf ] ,
            'M0bin': [0,inf],
            'k_bin' : [0,inf],
            'm_0keep': [-inf,inf],
            'k_keep' : [0,inf],
            'R_V' : [0,inf],

        }
        #Parameter list
        parameters = results['parameter'].to_list()
        #Adapt based on user choices
        from numpy import log10
        if 'age_gyr' in parameters:
            limits['age_gyr'] = [ 10**( logt - 9 ) for logt in limits['logAge']  ]
        if 'age_myr' in parameters:
            limits['age_myr'] = [ 10**( logt - 6 ) for logt in limits['logAge']  ]
        if 'd_kpc' in parameters:
            limits['d_kpc'] = [ 5*log10( d*1000 ) - 5 for d in limits['(m-M)0']  ]
        if 'd_pc' in parameters:
            limits['d_kpc'] = [ 5*log10( d ) - 5 for d in limits['(m-M)0']  ]
        #
        # Resample function
        #
        def resample(samples,parameter,minval=-inf,maxval=inf):
            #Boolean for controling the sampling process
            all_good = False
            random_counter = 1
            #Index 
            index = results.index[results['parameter']==parameter].array[0]
            while not all_good:
                bad_index = (samples[parameter] < minval) |  (samples[parameter] > maxval)
                bad_samples = sum(bad_index)
                #Evaluate if resampling is needed
                if bad_samples == 0:
                    all_good = True
                #If not, resample
                else:
                    samples.loc[bad_index,parameter] =  skewnorm.rvs( a = results.at[index,'a'], 
                                                                    loc = results.at[index,'loc'], 
                                                                    scale = results.at[index,'scale'],
                                                                    size = bad_samples, random_state=seed+index+random_counter )
                    random_counter +=1
        #Resample accordingly
        for i in range(0,len(results)):
            parameter_limits = limits[results.at[i,'parameter']]
            resample( results_sampled, results.at[i,'parameter'], parameter_limits[0], parameter_limits[1]   )
        #
        # Probabilities
        #
        results_sampled['logprob'] = 0
        for i in range(0,len(results)):
            results_sampled['logprob'] += skewnorm.logpdf( results_sampled[results.at[i,'parameter']] ,
                                                        a = results.at[i,'a'], loc = results.at[i,'loc'], scale = results.at[i,'scale'] )
        #Max probability
        max_prob = 0
        for i in range(0,len(results)):
            max_prob += skewnorm.logpdf( results.at[i,'value'] ,
                                            a = results.at[i,'a'], loc = results.at[i,'loc'], scale = results.at[i,'scale'] )
        #Ratio
        from numpy import exp
        results_sampled['Ratio'] = exp( results_sampled['logprob'] - max_prob )
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        #Create figure
        from numpy import ceil
        ncols = 4
        nrows = int(ceil(len(parameters)/ncols))
        fig,ax = plt.subplots( nrows, ncols, layout='constrained', figsize=(10,2*nrows) )
        #Iterate over parameter
        from numpy import argwhere,linspace
        from scipy.stats import skewnorm
        from scipy.integrate import simpson
        from astropy.visualization import hist
        for i in range(0,len(parameters)):
            p = parameters[i]
            a = results.at[ i , 'a' ]
            loc = results.at[ i , 'loc' ]
            scale = results.at[ i , 'scale' ]
            res = results.at[ i , 'value' ]
            err = results.at[ i , 'error' ]
            #Sample
            x = linspace( max([res-5*err,limits[p][0]]), min([res+5*err,limits[p][1]]), 1000 )
            prob = skewnorm.pdf( x, a = a, loc = loc, scale = scale )
            area = simpson(prob,x=x)
            #Plot
            row = i//ncols
            col = i%ncols
            ax[row,col].plot(x,prob/area)
            #Histogram
            hist(results_sampled[results.at[i,'parameter']],ax=ax[row,col],bins='knuth',density=True,color='tab:gray',zorder=-1,alpha=0.5)
            #Label
            ax[row,col].set_xlabel(p)
            ax[row,col].set_ylabel('Prob.')
        #
        # Return
        #
        display(results_sampled.head())
        return fig, results_sampled


    def SampleMixedSyntCMD(solutions,inputs,Nstars_per_solution,stellar_parameter_list,cluster_data,seed):
        #
        # Addapt solutions based on user choices for parameters
        #
        from numpy import log10
        if solutions.columns[0] == 'age_gyr':
            solutions['logAge'] = log10( solutions['age_gyr']  ) + 9
        if solutions.columns[0] == 'age_myr':
            solutions['logAge'] = log10( solutions['age_myr']  ) + 6
        if solutions.columns[2] == 'd_kpc':
            solutions['(m-M)0'] = 5*log10( solutions['d_kpc']*1000 ) - 5 
        if solutions.columns[2] == 'd_pc':
            solutions['(m-M)0'] = 5*log10( solutions['d_pc'] ) - 5
        #
        # Parameters for synthetic CMD
        #
        #Age list and metalicity list
        grid_path = inputs['grid_path'].replace('\\','/')
        _,mh_list,_,age_list = MISC.GetAgeMetList( grid_path )
        #List of bands and colors of the isochrone
        band_list = inputs['band_list_iso']
        band_num = len(band_list)
        color_list = inputs['color_fit_iso']
        mag_list = inputs['mag_fit_iso']
        iso_fit_columns = color_list + mag_list
        #RV
        if not inputs['fit_RV']:
            solutions['R_V'] = inputs['RV_value']
        #Error function
        error_functions = inputs['error_functions']
        #Inclination angles/label
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        #Age and metallicity grid precision
        age_precision = inputs['log_age_prec']
        mh_precision =  inputs['mh_prec']
        #Extinction law coefficients
        extlaw_coeffs = inputs['extinction_coeffs']
        #Photometric limit
        phot_lim = inputs['phot_lim']
        #Band for stellar removal
        removal_band = inputs['band_for_removal_iso']
        #Isocrhone mass labels
        mini_label = inputs['initial_mass_iso']
        #Interpolation recipe
        if inputs['inclination'] == None:
                IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        #
        # Generate individual synthetic CMDs
        #
        from pandas import read_csv, DataFrame,concat
        mixed_syntCMD = DataFrame()
        #Iterate over solutions
        from tqdm import tqdm
        for i in tqdm(range(0,len(solutions))):
            #Ages and metallicities
            mh = MISC.Round_to_Ref( solutions.at[i,'[M/H]'] ,mh_list)
            logage = MISC.Round_to_Ref(solutions.at[i,'logAge'],age_list)
            #Other parameters
            dm = solutions.at[i,'(m-M)0']
            av = solutions.at[i,'A_V']
            rv = solutions.at[i,'R_V']
            binary_prob_params = [ solutions.at[i,'M0bin'] , solutions.at[i,'k_bin']  ]
            keeping_prob_params = [ solutions.at[i,'m_0keep'] , solutions.at[i,'k_keep']  ]
            #Filename
            filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                    precAge=age_precision,precMH=mh_precision).replace('-','n').replace('.','d')
            # Import isochrone
            isochrone = read_csv('{}/{}.dat'.format(grid_path,filename),sep=',')
            #Displace isochrone
            #for j in range(0,band_num): isochrone[ band_list[j] ] += dm + av * (extlaw_coeffs[0][j] + extlaw_coeffs[1][j]/rv)
            DisplaceIsoFun = MISC.DisplaceCMDfunction( inputs['extinction_corrections'] )
            DisplaceIsoFun(iso,inputs['band_list_iso'],dm,av,inputs['RV_value'], inputs['extinction_coeffs'] , inputs['extinction_corrections'] )
            # Random numbers
            RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(5*Nstars_per_solution, band_num,seed=i+seed)
            # Sample synthetic CMD
            extra_params = [ par for par in stellar_parameter_list if par not in [inc_label,mini_label]]
            syntCMD = SyntheticCMD.GenerateSyntCMD(isochrone,RNuniform,RNnormal,IsoInterpFun,
                                                                    phot_lim, removal_band,
                                                                    mini_label,
                                                                    binary_prob_params,inputs['binary_min_mass_fraction'],
                                                                    band_list,color_list,
                                                                    error_functions,
                                                                    keeping_prob_params,
                                                                    inc_label,inc_angles,
                                                                    extra_columns=stellar_parameter_list)
            syntCMD['logprob'] = solutions.at[i,'logprob']
            syntCMD['Ratio'] = solutions.at[i,'Ratio']
            mixed_syntCMD = concat([mixed_syntCMD,syntCMD.sample(Nstars_per_solution,replace=False,random_state=i+seed)])
        mixed_syntCMD.sort_values(by='logprob',inplace=True)
        mixed_syntCMD.reset_index(drop=True,inplace=True)
        display(mixed_syntCMD.head())
        #
        # Create figure
        #
        # Alter cluster data
        cluster_data_plot = cluster_data.copy()
        iso2obs = {v: k for k, v in inputs['bands_obs_iso'].items()}
        for k in iso2obs.keys():
            cluster_data_plot[k] = cluster_data[iso2obs[k]]
        for c in color_list:
            c1,c2 = c.split('-')
            cluster_data_plot[c] = cluster_data_plot[c1]-cluster_data_plot[c2]
        #Column info
        coltypes = ['col']*len(color_list) + ['mag']*len(mag_list)
        from numpy import linspace
        #Plot
        if len(mixed_syntCMD) > 5*len(cluster_data):
            mixed_syntCMD_plot = mixed_syntCMD.sample( 5*len(cluster_data) )
            print('For the plot, synthetic CMD was undersampled for 5x the cluster size')
        else:
            mixed_syntCMD_plot = mixed_syntCMD.copy()
        from numpy import log10
        fig,ax = Plotting.CornerVariablesSimpleColorbar( iso_fit_columns, coltypes, [ mixed_syntCMD_plot, cluster_data_plot],
                                                scatter_info = [  ['D', 10, log10(mixed_syntCMD_plot['Ratio']) ,'viridis', r'$\log(p-p_{\rm max})$', 1], ['.',5,'tab:red','tab:red',0.5] ],
                                                colorbar = [True,False]
                                            )
        return fig, mixed_syntCMD


    def DetermineParameters(inputs,figs,syntCMD,cluster_data,stellar_parameter_list,distance_thresh=10):
        #
        # Weight function 
        #
        from numpy import array,sum
        from warnings import catch_warnings
        def WeighedAverage(x,weight_matrix):
            with catch_warnings(action="ignore"):
                #Evaluate mean mass
                xmean = sum( (weight_matrix * x).T  , axis=0) / sum(weight_matrix,axis=1)
                #Evaluate errors
                nonzero = sum( weight_matrix > 0, axis=1 )  
                diference = (   array( [xmean]*len(x) ).T - x  )
                xstd = (sum(weight_matrix*diference**2,axis=1) / ((nonzero-1)/nonzero *  sum(weight_matrix,axis=1)))**0.5       
                del nonzero,diference
                return xmean, xstd
        from scipy.spatial.distance import cdist
        #
        # Creaty dummy columns for cluster data
        #
        cluster_data_dummy = cluster_data.copy()
        #
        band_list = inputs['band_list']
        error_list = inputs['error_list']
        error_dictionary = dict(zip(band_list,error_list))
        mag_fit = inputs['mag_fit']
        color_fit = inputs['color_fit']
        fit_cols = mag_fit + color_fit
        for i in range(0,len(fit_cols)):
            #Label
            label = 'x{}'.format(i)
            #Separate colors and magnitudes
            if '-' in fit_cols[i]:
                cluster_data_dummy[ label ] = cluster_data_dummy[ fit_cols[i] ]
                band1,band2 = fit_cols[i].split('-')
                error = (cluster_data_dummy[ error_dictionary[band1] ]**2 + cluster_data_dummy[ error_dictionary[band2] ]**2)**0.5
                cluster_data_dummy[ 'e'+label ] = error
            else:
                cluster_data_dummy[ label ] = cluster_data_dummy[ fit_cols[i] ]
                cluster_data_dummy[ 'e'+label ] = cluster_data_dummy[ error_dictionary[fit_cols[i]] ]
        #
        # Create dummy columns for synthetic CMD
        #
        syntCMD_dummy = syntCMD.copy()
        band_list = inputs['band_list_iso']
        mag_fit = inputs['mag_fit_iso']
        color_fit = inputs['color_fit_iso']
        fit_cols = mag_fit + color_fit
        dummy_dict = {}
        for i in range(0,len(fit_cols)):
            #Label
            label = 'x{}'.format(i)
            syntCMD_dummy[ label ] = syntCMD_dummy[ fit_cols[i] ]
            dummy_dict[ fit_cols[i] ] = label
        #
        # Distance estimation
        #  
        #Coordinate axes
        axes = [ 'x{}'.format(i) for i in range(0,len(fit_cols)) ]
        #Dummy columns
        cluster_data_dummy['dummy'] = 0
        syntCMD_dummy['dummy'] = 0
        #Break cluster data into chunks to avoid memory overflow due to large arrays
        from numpy import arange
        indexes = list(arange(0,len(cluster_data),100))
        if indexes[-1] != len(cluster_data): indexes += [len(cluster_data)]
        #Iterate over chunks
        from tqdm import tqdm
        from numpy import zeros,copy,exp
        from scipy.spatial.distance import cdist
        for i in tqdm(range(0,len(indexes)-1)):
            i0 = indexes[i]
            i1 = indexes[i+1] -1
            distance_norm = zeros( [i1-i0+1,len(syntCMD_dummy)] )
            #Evaluate 1D distance
            for ax in axes:
                #Euclidian distance
                distance = cdist( cluster_data_dummy.loc[i0:i1,[ax,'dummy']].to_numpy() , syntCMD_dummy[[ax,'dummy']].to_numpy() )
                #Divide by uncertainty
                distance_norm += (distance.T / cluster_data_dummy.loc[i0:i1,'e'+ax].to_numpy()).T **2 
                del distance  
            distance_norm = distance_norm**0.5
            #Weights
            weights = exp( -0.5 * distance_norm**2 )
            #Mask points too far
            index = distance_norm>distance_thresh
            weights_masked = copy(weights)
            weights_masked[index] = 0
            #Mask only binaries
            index_bin = index + ~syntCMD_dummy['IsBinary'].to_numpy()
            weights_masked_bin = copy(weights)
            weights_masked_bin[index_bin] = 0
            del distance_norm, index, index_bin
            #
            # Parameter estimation
            #
            #Estimate parameters for primary star
            for parameter in stellar_parameter_list:
                p, p_std = WeighedAverage( syntCMD_dummy[parameter+'_p'].to_numpy(), weights_masked )
                cluster_data.loc[i0:i1,parameter] = p
                cluster_data.loc[i0:i1,parameter+'_error'] = p_std
            #Binary probability
            binary_index  = syntCMD['IsBinary'].to_numpy().astype(int)
            bi, bi_std = WeighedAverage( binary_index, weights_masked )
            cluster_data.loc[i0:i1,'Binary_prob'] = bi
            cluster_data.loc[i0:i1,'Binary_prob_error'] = bi_std
            #Secondary star parameters
            for parameter in stellar_parameter_list:
                p, p_std = WeighedAverage( syntCMD_dummy[parameter+'_s'].to_numpy(), weights_masked_bin )
                cluster_data.loc[i0:i1,parameter+'_s'] = p
                cluster_data.loc[i0:i1,parameter+'_s_error'] = p_std
            del weights_masked, weights_masked_bin
        #
        # Figures
        #        
        mag_list = inputs['mag_fit_iso']
        color_list = inputs['color_fit_iso']
        fit_cols = mag_fit + color_fit
        # Alter cluster data
        cluster_data_plot = cluster_data.copy()
        iso2obs = {v: k for k, v in inputs['bands_obs_iso'].items()}
        for k in iso2obs.keys():
            cluster_data_plot[k] = cluster_data[iso2obs[k]]
        for c in color_list:
            c1,c2 = c.split('-')
            cluster_data_plot[c] = cluster_data_plot[c1]-cluster_data_plot[c2]
        #Column info
        iso_fit_columns = color_list + mag_list
        coltypes = ['col']*len(color_list) + ['mag']*len(mag_list)
        #Plotter function        
        def Plotter( param, suffix ):
            fig, ax = Plotting.CornerVariablesSimpleColorbar( iso_fit_columns, coltypes, [cluster_data_plot],
                                                scatter_info = [  ['o', 10, cluster_data[param] ,'viridis', param, 1]],
                                                colorbar = [True]
                                            )
            ax.set_title(param + suffix)
            #Add details
            x = dummy_dict[ax.get_xlabel().replace('$-$','-')]
            y = dummy_dict[ax.get_ylabel().replace('$-$','-')]
            #Define quantiles
            #magquantiles = cluster_data[inputs['band_for_removal']].quantile([0.05,0.5,0.95],interpolation='nearest').to_numpy()
            from numpy import linspace
            magquantiles = linspace(  cluster_data[inputs['band_for_removal']].quantile(0.05),  cluster_data[inputs['band_for_removal']].quantile(0.95), 3  )
            for magq in magquantiles:
                #Get quantiles
                closest_idx = (cluster_data_dummy[inputs['band_for_removal']] - magq).abs().idxmin()
                q = cluster_data_dummy.loc[closest_idx,:]
                ax.errorbar(q[x],q[y],
                             xerr=distance_thresh*q['e'+x],yerr=distance_thresh*q['e'+y],
                             c='tab:red',fmt='none',lw=2)

        for parameter in stellar_parameter_list:
            Plotter(  parameter, ' (primary)' )
            Plotter(  parameter+'_s', ' (companion)' )
        Plotter('Binary_prob','')
        #
        # Finish
        #
        '''

        for parameter in stellar_parameter_list:
            #Primary
            fig, ax = Plotting.CornerVariablesSimpleColorbar( iso_fit_columns, coltypes, [cluster_data_plot],
                                                scatter_info = [  ['o', 10, cluster_data[parameter] ,'viridis', r'$\log(p-p_\text{max})$', 1]],
                                                colorbar = [True,False]
                                            )
            ax.set_title(parameter + ' (primary)')
            figs[parameter+'_p'] = fig
            #Secondary
            fig, ax = Plotting.CornerVariablesSimpleColorbar( iso_fit_columns, coltypes, [cluster_data_plot],
                                                scatter_info = [  ['o', 10, cluster_data[parameter+'_s'] ,'viridis', r'$\log(p-p_\text{max})$', 1]],
                                                colorbar = [True,False]
                                            )
            ax.set_title(parameter + ' (companion)')
            figs[parameter+'_s'] = fig
        #Binary probability
        fig, ax = Plotting.CornerVariablesSimpleColorbar( iso_fit_columns, coltypes, [cluster_data_plot],
                                                scatter_info = [  ['o', 10, cluster_data['Binary_prob'] ,'viridis', r'$\log(p-p_\text{max})$', 1]],
                                                colorbar = [True,False]
                                            )
        ax.set_title('Binary prob')
        figs['Binary_prob'] = fig
        return p
        '''

class IntegratedProperties:

    def NumberVariability(inputs,results,mass_label,mag_label,total_pop_size):
        #
        # Addapt solutions based on user choices for parameters
        #
        from numpy import log10,inf
        if results.at[0,'parameter'] == 'age_gyr':
            logage = log10( results.at[0,'value']  ) + 9
        elif results.at[0,'parameter'] == 'age_myr':
            logage = log10( results.at[0,'value']) + 6
        else:
            logage = results.at[0,'parameter']
        #
        if results.at[2,'parameter'] == 'd_kpc':
            dm0 = 5*log10( results.at[2,'value']*1000 ) - 5 
        elif results.at[2,'parameter'] == 'd_pc':
            dm0 = 5*log10( results.at[2,'value'] ) - 5
        else:
            dm0 = results.at[2,'value']
        #
        mh = results.at[1,'value']
        av = results.at[3,'value']
        dav = results.at[4,'value']
        if inputs['fit_RV'] == True:
            rv = results.at[len(results),'value']
        else:
            rv = inputs['RV_value']
        #
        # Get all the necessary parameters
        #
        from pandas import read_csv
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        #Common parameters
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'],len(inputs['band_list_iso']))
        phot_lim = inputs['phot_lim']
        removal_band = inputs['band_for_removal_iso']
        mini_label = inputs['initial_mass_iso']
        band_list = inputs['band_list_iso']
        color_list = inputs['color_fit_iso']
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        binary_prob_params = (0,-inf)#inputs['binary_function_params']
        
        keeping_prob_params = (inf,inf)#inputs['removal_function_params']
        error_functions = inputs['error_functions']
        columns_fit_iso = inputs['color_fit_iso'] + inputs['mag_fit_iso'] 
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        #
        # Initiate loop
        #
        initial_pop_size = 1000 
        delta_size = 1000
        pop_size_list = []
        #Isochrone
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                            precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
        iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
        #Random number sampling
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(total_pop_size,len(inputs['band_list_iso']))
        #SyntCMD
        syntCMD = SyntheticCMD.GenerateSyntCMD(iso,dm0,av,rv,dav, 
                                                RNuniform,RNnormal,
                                                IsoInterpFun,
                                                extinction_law_coeffs,
                                                DisplaceMagFun,
                                                inputs['log_effective_temperature'],
                                                inf, removal_band,
                                                mini_label,
                                                binary_prob_params,inputs['binary_min_mass_fraction'],
                                                band_list,color_list,
                                                error_functions,
                                                keeping_prob_params,
                                                inc_label,inc_angles,
                                                extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters']+[mass_label])
        
        #
        masses = []
        mags = []
        numbers = []
        while initial_pop_size <= total_pop_size:
            sample = syntCMD.loc[:initial_pop_size,:]
            #
            numbers += [initial_pop_size]
            masses += [sum(sample[mass_label+'_p'])]
            mags += [-2.5*log10(sum(10**(sample[mag_label]/-2.5)))]
            #Increase population size
            pop_size_list += [ initial_pop_size ]
            initial_pop_size += delta_size
            if initial_pop_size//delta_size > 9: delta_size*=10    
        #
        # Figure
        #
        import matplotlib.pyplot as plt
        from numpy import array
        fig = plt.figure(figsize=(10,10),layout='constrained')
        gs = fig.add_gridspec( 3,3 )
        #
        ax = fig.add_subplot(gs[0,:])
        ax.plot(numbers,log10(masses)+array(mags)/2.5,marker='o')
        ax.set_xlabel(r'$N$')
        ax.set_ylabel(r'$\log M/M_\odot - {}/2.5$'.format(mag_label))
        ax.set_xscale('log')
        #
        ax = fig.add_subplot(gs[1,:])
        ax.plot(numbers,log10(numbers)+array(mags)/2.5,marker='o')
        ax.set_xlabel(r'$N$')
        ax.set_ylabel(r'$\log N - {}/2.5$'.format(mag_label))
        ax.set_xscale('log')
        #
        x = [log10(numbers),log10(numbers),log10(masses)]
        xlabel = [r'$\log N$',r'$\log N$',r'$\log M/M_\odot$']
        y = [mags,log10(masses),mags]
        ylabel = [r'${}$'.format(mag_label),r'$\log M/M_\odot$',r'${}$'.format(mag_label)]
        axs = [ fig.add_subplot(gs[2,j]) for j in (0,1,2)]
        for i in (0,1,2):
            axs[i].plot(x[i],y[i],marker='o')
            axs[i].set_xlabel(xlabel[i])
            axs[i].set_ylabel(ylabel[i])
            
        return syntCMD

    def CalculateMassFluxRatio(inputs,solutions,results,mass_label,mag_label,Nstars,IntMag):
        #
        # Addapt solutions based on user choices for parameters
        #
        from numpy import log10
        if solutions.columns[0] == 'age_gyr':
            solutions['logAge'] = log10( solutions['age_gyr']  ) + 9
        if solutions.columns[0] == 'age_myr':
            solutions['logAge'] = log10( solutions['age_myr']  ) + 6
        if solutions.columns[2] == 'd_kpc':
            solutions['(m-M)0'] = 5*log10( solutions['d_kpc']*1000 ) - 5 
        if solutions.columns[2] == 'd_pc':
            solutions['(m-M)0'] = 5*log10( solutions['d_pc'] ) - 5
        if inputs['fit_RV'] == False:
            solutions['R_V'] = 3.1
        #
        # Get all the necessary parameters
        #
        from pandas import read_csv
        from numpy import inf
        if inputs['inclination'] == None:
            IsoInterpFun = SyntheticCMD.InterpolateStarsNoRot
        else: 
            IsoInterpFun = SyntheticCMD.InterpolateStarsRot
        #Common parameters
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(inputs['initial_size'],len(inputs['band_list_iso']))
        phot_lim = inputs['phot_lim']
        removal_band = inputs['band_for_removal_iso']
        mini_label = inputs['initial_mass_iso']
        band_list = inputs['band_list_iso']
        color_list = inputs['color_fit_iso']
        inc_label = inputs['inclination']
        inc_angles = inputs['inc_angles']
        binary_prob_params = (0,-inf)#inputs['binary_function_params']
        keeping_prob_params = (inf,inf)#inputs['removal_function_params']
        error_functions = inputs['error_functions']
        columns_fit_iso = inputs['color_fit_iso'] + inputs['mag_fit_iso'] 
        extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
        extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
        DisplaceMagFun = MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
        #
        # Random numbers
        #
        RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(int(Nstars),len(inputs['band_list_iso']))
        #
        # Start iterations
        #
        masses = []
        mags = []
        from tqdm import tqdm
        for i in tqdm(range(0,len(solutions))):
            logage = solutions.at[i,'logAge']
            mh = solutions.at[i,'[M/H]']
            dm0 = solutions.at[i,'(m-M)0']
            av = solutions.at[i,'A_V']
            dav = solutions.at[i,'dA_V']
            rv = solutions.at[i,'R_V']
            #
            filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                    precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
            iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
            #
            syntCMD = SyntheticCMD.GenerateSyntCMD(iso,dm0,av,rv,dav, 
                                                    RNuniform,RNnormal,
                                                    IsoInterpFun,
                                                    extinction_law_coeffs,
                                                    DisplaceMagFun,
                                                    inputs['log_effective_temperature'],
                                                    inf, removal_band,
                                                    mini_label,
                                                    binary_prob_params,inputs['binary_min_mass_fraction'],
                                                    band_list,color_list,
                                                    error_functions,
                                                    keeping_prob_params,
                                                    inc_label,inc_angles,
                                                    extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters']+[mass_label])
            masses += [sum(syntCMD[mass_label+'_p'])]
            mags += [-2.5*log10(sum(10**(syntCMD[mag_label]/-2.5)))]
        # Ratio
        from numpy import array
        from numpy import mean, std
        mass_ratios = log10(masses) + array(mags)/2.5
        number_ratios = log10(Nstars) + array(mags)/2.5
        #
        if IntMag !=None:
            Nstars2 = int( 10**( mean(number_ratios) - IntMag/2.5 ) )
            masses = []
            mags = []
            # Addapt solutions based on user choices for parameters
            from numpy import log10
            if results.at[0,'parameter'] == 'age_gyr':
                logage = log10( results.at[0,'value']  ) + 9
            elif results.at[0,'parameter'] == 'age_myr':
                logage = log10( results.at[0,'value']) + 6
            else:
                logage = results.at[0,'parameter']
            #
            if results.at[2,'parameter'] == 'd_kpc':
                dm0 = 5*log10( results.at[2,'value']*1000 ) - 5 
            elif results.at[2,'parameter'] == 'd_pc':
                dm0 = 5*log10( results.at[2,'value'] ) - 5
            else:
                dm0 = results.at[2,'value']
            #
            mh = results.at[1,'value']
            av = results.at[3,'value']
            dav = results.at[4,'value']
            if inputs['fit_RV'] == True:
                rv = results.at[len(results),'value']
            else:
                rv = inputs['RV_value']
            #
            filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                    precAge=inputs['log_age_prec'],precMH=inputs['mh_prec']).replace('-','n').replace('.','d')
            iso = read_csv('{}/{}.dat'.format(inputs['grid_path'],filename),sep=',')
            #
            # Iterate
            #
            for j in tqdm(range(0,1000)):
                RNuniform,RNnormal  = SyntheticCMD.RandomNumberGenerator(int(Nstars2),len(inputs['band_list_iso']),seed=j+1)
                syntCMD = SyntheticCMD.GenerateSyntCMD(iso,dm0,av,rv,dav, 
                                                    RNuniform,RNnormal,
                                                    IsoInterpFun,
                                                    extinction_law_coeffs,
                                                    DisplaceMagFun,
                                                    inputs['log_effective_temperature'],
                                                    inf, removal_band,
                                                    mini_label,
                                                    binary_prob_params,inputs['binary_min_mass_fraction'],
                                                    band_list,color_list,
                                                    error_functions,
                                                    keeping_prob_params,
                                                    inc_label,inc_angles,
                                                    extra_columns=[inputs['log_effective_temperature']]+inputs['additional_stellar_parameters']+[mass_label])
                masses += [sum(syntCMD[mass_label+'_p'])]
                mags += [-2.5*log10(sum(10**(syntCMD[mag_label]/-2.5)))]
            #New ratios
            mass_ratios2 = log10(masses) + array(mags)/2.5
            #
            #
        print('Mass-flux ratio: log M/Msun + {}/2.5'.format(mag_label))
        print('','Mean value:',mean(mass_ratios) )
        print('','Standard deviation (internal):',std(mass_ratios) )
        if IntMag !=None:
            print('','Standard deviation (external*):',std(mass_ratios2) )
            print('','Standard deviation (total):',(std(mass_ratios2)**2+std(mass_ratios)**2)**0.5 )
            print('','','* 1000 iteratios with {} artificial stars'.format(Nstars2))

                
            





        




class Plotting:

    def PlotConfig():
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator
        SMALL_SIZE = 13
        MEDIUM_SIZE = 13
        BIGGER_SIZE = 16
        plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fon
        #
        return SMALL_SIZE,MEDIUM_SIZE,BIGGER_SIZE

        

        

    def CornerVariables( columns, coltypes, data_list, scatter_info, hist_info, bin_list ):
        #
        # Plots data in a corner plot for each column
        #
        #Create figure
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, FixedLocator
        ncol = len(columns)
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        #Iterate over data
        for k in range(0,len(data_list)):
            data = data_list[k]
            marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
            hist_type , hist_hatch, hist_fcolor, hist_ecolor, hist_alpha = hist_info[k]
            #Iterate over subplots
            for i in range(0,ncol):
                y = columns[i]
                for j in range(0,ncol):
                    x = columns[j]
                    #Empty frames
                    if i < j: ax[i,j].axis('off')
                    #Same frame
                    if i==j:
                        bins = bin_list[j]
                        ax[i,j].hist( data[x], bins=bins, histtype=hist_type ,facecolor=hist_fcolor, edgecolor=hist_ecolor, alpha=hist_alpha, hatch=hist_hatch )
                        if (coltypes[i]=='mag')&(k==0): ax[i,j].invert_xaxis()
                    #Different frame
                    if i > j:
                        ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha , rasterized=True)
                        if (coltypes[j]=='mag')&(k==0): ax[i,j].invert_xaxis()
                        if (coltypes[i]=='mag')&(k==0): ax[i,j].invert_yaxis()
                    #Labels
                    if i == ncol-1:
                        ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                    if (j == 0)&(i>0):
                        ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                    ax[i,j].xaxis.set_minor_locator(AutoMinorLocator())
                    ax[i,j].yaxis.set_minor_locator(AutoMinorLocator())
                    ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
        #Limits and ticks
        for i in range(0,ncol):
            for j in range(0,ncol):
                if i>j:
                    ax[i,j].set_xlim(ax[j,j].get_xlim())
                if j>i:
                    ax[i,j].set_ylim(ax[j,j].get_xlim())
                xticks = ax[ncol-1,j].get_xticks()
                ax[i,j].xaxis.set_major_locator(FixedLocator(xticks))
                if i<ncol-1:
                    ax[i,j].tick_params( axis='x', labelsize=0 )
                yticks = ax[i,0].get_yticks()
                ax[i,j].yaxis.set_major_locator(FixedLocator(yticks))
                if j>0:
                    ax[i,j].tick_params( axis='y', labelsize=0 )
                if j == i :
                    ax[i,j].set_yticks([])
        #Adjust
        fig.tight_layout()
        fig.subplots_adjust(hspace=0,wspace=0)
        #Return
        return fig,ax

    def CornerVariablesDouble( columns, coltypes, data_list, scatter_info, hist_info, bin_list ):
        #
        # Plots data in a corner plot for each column using both sides
        #
        #Create figure
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, FixedLocator
        ncol = len(columns)
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        #zorder
        zorders = list(range(0,len(data_list)))
        #Iterate over data
        for k in range(0,len(data_list)):
            data = data_list[k]
            marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
            hist_type , hist_hatch, hist_fcolor, hist_ecolor, hist_alpha = hist_info[k]
            #Iterate over subplots
            for i in range(0,ncol):
                y = columns[i]
                for j in range(0,ncol):
                    x = columns[j]
                    #Same frame
                    if i==j:
                        bins = bin_list[j]
                        ax[i,j].hist( data[x], bins=bins, histtype=hist_type ,facecolor=hist_fcolor, edgecolor=hist_ecolor, alpha=hist_alpha, hatch=hist_hatch )
                        if (coltypes[i]=='mag')&(k==0): ax[i,j].invert_xaxis()
                    #Different frame
                    if i > j:
                        ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha , rasterized=True,zorder=zorders[k])
                    if i < j:
                        ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha , rasterized=True,zorder=zorders[::-1][k])
                    #Labels
                    #if i == ncol-1:
                    #    ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                    #if (j == 0)&(i>0):
                    #    ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                    ax[i,j].xaxis.set_minor_locator(AutoMinorLocator())
                    ax[i,j].yaxis.set_minor_locator(AutoMinorLocator())
                    ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
            #Limits and ticks
            for n in range(0,ncol):
                for m in range(0,ncol):
                    ax[n,m].tick_params(axis='both',direction='in',top=True,right=True)
                    if n < ncol-1:
                        ax[n,m].set_xticklabels([])
                    else:
                        ax[n,m].set_xlabel(columns[m].replace('-','$-$'))
                    #
                    if (m > 0) & (m<ncol-1): 
                        ax[n,m].set_yticklabels([])
                    elif m!=n:
                        ax[n,m].set_ylabel(columns[n].replace('-','$-$'))
                    if m == ncol-1:
                        ax[n,m].tick_params(labelleft=False,labelright=True)
                    #
                    if (m == ncol-1) & (m !=n):
                        ax[n,m].yaxis.set_label_position('right')
                        ax[n,m].set_ylabel(columns[n].replace('-','$-$'))
                    if (n == 0) &(n!=m) :
                        ax[n,m].xaxis.set_label_position('top')
                        ax[n,m].set_xlabel(columns[m].replace('-','$-$'))
                    if n==m:
                        ax[n,m].set_yticks([])
            for n in range(0,ncol):
                p = columns[n]
                for m in range(0,ncol):
                    ax[m,n].set_xlim(min(data_list[0][p]),max(data_list[0][p]))
                    if n!=m: ax[n,m].set_ylim(min(data_list[0][p]),max(data_list[0][p]))
            for n in range(0,ncol):
                for m in range(0,ncol):
                    if (coltypes[m]=='mag'): ax[m,n].invert_yaxis()
                    if (coltypes[n]=='mag'): ax[m,n].invert_xaxis()
                            
        #Adjust
        fig.tight_layout()
        fig.subplots_adjust(hspace=0,wspace=0)
        #Return
        return fig,ax

    def CornerVariablesSimple( columns, coltypes, data_list, scatter_info ):
        #
        # Plots data in a corner plot for each column
        #
        #Create figure
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, FixedLocator
        ncol = len(columns)-1
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        if ncol > 1:
            #Iterate over data
            for k in range(0,len(data_list)):
                data = data_list[k]
                marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
                #Iterate over subplots
                for i in range(0,ncol):
                    y = columns[i+1]
                    for j in range(0,ncol):
                        x = columns[j]
                        #Empty frames
                        if i < j: ax[i,j].axis('off')
                        else:
                            ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha , rasterized=True)
                            if (coltypes[j]=='mag')&(k==0): ax[i,j].invert_xaxis()
                            if (coltypes[i+1]=='mag')&(k==0): ax[i,j].invert_yaxis()
                        #Labels
                        if i == ncol-1:
                            ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                        if (j == 0):
                            ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                        ax[i,j].xaxis.set_minor_locator(AutoMinorLocator())
                        ax[i,j].yaxis.set_minor_locator(AutoMinorLocator())
                        ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
            #Limits and ticks
            for i in range(0,ncol):
                for j in range(0,ncol):
                    if i>j:
                        ax[i,j].set_xlim(ax[j,j].get_xlim())
                    if j>i:
                        ax[i,j].set_ylim(ax[j,j].get_xlim())
                    xticks = ax[ncol-1,j].get_xticks()
                    ax[i,j].xaxis.set_major_locator(FixedLocator(xticks))
                    if i<ncol-1:
                        ax[i,j].tick_params( axis='x', labelsize=0 )
                    yticks = ax[i,0].get_yticks()
                    ax[i,j].yaxis.set_major_locator(FixedLocator(yticks))
                    if j>0:
                        ax[i,j].tick_params( axis='y', labelsize=0 )
            #Adjust
            fig.tight_layout()
            fig.subplots_adjust(hspace=0,wspace=0)
        else:
            x = columns[0]
            y = columns[1]
            for k in range(0,len(data_list)):
                data = data_list[k]
                marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
                ax.scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha,rasterized=True)
                if (coltypes[0]=='mag')&(k==0): ax.invert_xaxis()
                if (coltypes[1]=='mag')&(k==0): ax.invert_yaxis()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.tick_params(axis='both',which='both',direction='in',right=True,top=True)
            ax.set_xlabel( x.replace('-',r'$-$') )
            ax.set_ylabel( y.replace('-',r'$-$') )
            fig.tight_layout()
        #Return
        return fig,ax
    
    def CornerVariablesSimpleColorbar( columns, coltypes, data_list, scatter_info,colorbar ):
        #
        # Plots data in a corner plot for each column
        #
        #Create figure
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, FixedLocator
        ncol = len(columns)-1
        fsize = min( [ 3*ncol, 10 ] )
        fig,ax = plt.subplots( ncol,ncol, figsize=(fsize,fsize))
        if ncol > 1:
            #Iterate over data
            for k in range(0,len(data_list)):
                data = data_list[k]
                if colorbar[k]:
                    marker_type, marker_size, color_arr, cbar, cbar_label, marker_alpha = scatter_info[k]
                else:
                    marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
                #Iterate over subplots
                for i in range(0,ncol):
                    y = columns[i+1]
                    for j in range(0,ncol):
                        x = columns[j]
                        #Empty frames
                        if i < j: ax[i,j].axis('off')
                        else:
                            if colorbar[k]:
                                sc = ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,c=color_arr,cmap=plt.cm.get_cmap(cbar),alpha=marker_alpha , rasterized=True)
                            else:
                                ax[i,j].scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha , rasterized=True)
                            if (coltypes[j]=='mag')&(k==0): ax[i,j].invert_xaxis()
                            if (coltypes[i+1]=='mag')&(k==0): ax[i,j].invert_yaxis()
                        #Labels
                        if i == ncol-1:
                            ax[i,j].set_xlabel( x.replace('-',r'$-$') )
                        if (j == 0):
                            ax[i,j].set_ylabel( y.replace('-',r'$-$') )
                        ax[i,j].xaxis.set_minor_locator(AutoMinorLocator())
                        ax[i,j].yaxis.set_minor_locator(AutoMinorLocator())
                        ax[i,j].tick_params(axis='both',which='both',direction='in',right=True,top=True)
            #Limits and ticks
            for i in range(0,ncol):
                for j in range(0,ncol):
                    if i>j:
                        ax[i,j].set_xlim(ax[j,j].get_xlim())
                    if j>i:
                        ax[i,j].set_ylim(ax[j,j].get_xlim())
                    xticks = ax[ncol-1,j].get_xticks()
                    ax[i,j].xaxis.set_major_locator(FixedLocator(xticks))
                    if i<ncol-1:
                        ax[i,j].tick_params( axis='x', labelsize=0 )
                    yticks = ax[i,0].get_yticks()
                    ax[i,j].yaxis.set_major_locator(FixedLocator(yticks))
                    if j>0:
                        ax[i,j].tick_params( axis='y', labelsize=0 )
            #Adjust
            fig.tight_layout()
            fig.subplots_adjust(hspace=0,wspace=0)
        else:
            x = columns[0]
            y = columns[1]
            for k in range(0,len(data_list)):
                data = data_list[k]
                if colorbar[k]:
                    marker_type, marker_size, color_arr, cbar, cbar_label, marker_alpha = scatter_info[k]
                    sc = ax.scatter(data[x],data[y],marker=marker_type,s=marker_size,c=color_arr,cmap=plt.cm.get_cmap(cbar),alpha=marker_alpha , rasterized=True)
                else:
                    marker_type, marker_size, marker_fcolor, marker_ecolor, marker_alpha = scatter_info[k]
                    ax.scatter(data[x],data[y],marker=marker_type,s=marker_size,facecolor=marker_fcolor,edgecolor=marker_ecolor,alpha=marker_alpha,rasterized=True)
                if (coltypes[0]=='mag')&(k==0): ax.invert_xaxis()
                if (coltypes[1]=='mag')&(k==0): ax.invert_yaxis()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.tick_params(axis='both',which='both',direction='in',right=True,top=True)
            ax.set_xlabel( x.replace('-',r'$-$') )
            ax.set_ylabel( y.replace('-',r'$-$') )
            fig.tight_layout()
        #Colorbar
        
        fig.colorbar(sc,ax=ax,label = cbar_label)
        #Return
        return fig,ax


    def Isochrone(ax,plot_info,iso,colx,coly,rotation=False,inclination=''):
        #Get isochrone info
        color, ls, lw = plot_info
        #Fork based in rotation
        if rotation == True:
            inclinations = [ iso[inclination].min(), iso[inclination].max() ]
            for i in inclinations:
                idx = iso[inclination] == i
                ax.plot( iso.loc[idx,colx],iso.loc[idx,coly], c=color, ls=ls,lw=lw )
        else:
            ax.plot( iso[colx],iso[coly], c=color, ls=ls,lw=lw )
       
class MISC:

    def logGaussianTrunc( x, params):
        mean, std, x0, x1 = params 
        from numpy import inf
        if x0 <= x <=x1: return -0.5*(x-mean)**2/std**2
        else: return -inf

    def logNormTrunc(x,params):
        mu,sig,x0,x1 = params
        from numpy import inf,log
        if x0 <= x <=x1: return -log(x*sig) - (log(x)-mu)**2/(2*sig**2) 
        else: return -inf

    def logBox( x, params):
        x0, x1 = params
        from numpy import inf
        if x0 <= x <=x1: return 0
        else: return -inf

    def logInverseX( x, params ):
        x0,x1 = params
        from numpy import inf,log
        if x0 <= x <= x1 : return -log(x)
        else: return -inf

    def BinaryFunction(mass,mass0,k):
        from numpy import sin,pi
        return sin( 0.5*pi / ( 1 + (mass/mass0)**-k ) )

    def DisplaceMagnitudeFunction(extinction_law_type):
        # Simple extinction law
        if extinction_law_type == 'Simple':
            def ExtinctionLawSimple( mag_abs, dm0, AV, band_extinction_law_coeffs, RV = 0, logTe = 0 ):
                return mag_abs + dm0 + AV * band_extinction_law_coeffs['coeff']
            return ExtinctionLawSimple
        if extinction_law_type == 'Ferreira+2026':
            def ExtinctionLawFerreira2026(mag_abs, dm0, AV, band_coeffs, RV, logTe):
                AV0 = 1.0
                AV1 = AV
                AV2 = AV * AV
                #
                RV0 = 1.0
                RV1 = RV
                RV2 = RV * RV
                #
                T1 = logTe
                T2 = T1 * T1
                T3 = T2 * T1
                T4 = T3 * T1
                #                
                coeff_ratio = band_coeffs['a'] + band_coeffs['b'] / RV
                #
                for a, AVa in enumerate((AV0, AV1, AV2)):
                    for r, RVr in enumerate((RV0, RV1, RV2)):
                        if a + r > 2:
                            continue
                        fac = AVa * RVr #* AV
                        coeff_ratio += (
                            band_coeffs[f'C{a}{r}0'] * fac
                            + band_coeffs[f'C{a}{r}1'] * fac * T1
                            + band_coeffs[f'C{a}{r}2'] * fac * T2
                            + band_coeffs[f'C{a}{r}3'] * fac * T3
                            + band_coeffs[f'C{a}{r}4'] * fac * T4
                        )
                return mag_abs + dm0 + AV * coeff_ratio 
            return ExtinctionLawFerreira2026


    
    def RemovalFunction(mag,mag0,k):
        from numpy import exp
        return 1/( 1 + exp( k*(mag-mag0) ) )
    
    def GetAgeMetList(grid_path):
        from os import listdir
        MHdirs = listdir(grid_path) 
        mh_list = []
        for MHdir in MHdirs:
            mh_list += [ float(MHdir.replace('MH','').replace( 'n','-' ).replace('d','.')) ]
        Agefiles = listdir('{}/{}'.format(grid_path,MHdirs[0])) 
        age_list = []
        for Agefile in Agefiles:
            age_list += [ float(Agefile.replace('logAge','').replace( '.dat','' ).replace('d','.')) ]
        return(MHdirs,mh_list,Agefiles,age_list)
    
    def Round_to_Ref(x,xref):
        from numpy import argmin
        return xref[ argmin((x-xref)**2) ] 

    




    