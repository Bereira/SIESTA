def logPosterior(parameters):
    #Get parameters
    raw_logage,raw_mh,dm,av = parameters[:4]
    dav_frac = parameters[4]
    dav = av * dav_frac
    binary_prob_params = parameters[5:7]
    keeping_prob_params = parameters[7:9]
    #
    # Prior evaluation
    #
    logprior  = logprior_age( raw_logage , logprior_age_params)
    logprior += logprior_mh( raw_mh , logprior_mh_params) 
    logprior += logprior_dm( dm , logprior_dm_params)
    logprior += logprior_av( av , logprior_ext_params) 
    logprior += logprior_dAVfrac( dav_frac , logprior_dAVfrac_params) 
    logprior += logprior_binf_1( binary_prob_params[0], logprior_binf_1_params )
    logprior += logprior_binf_2( binary_prob_params[1], logprior_binf_2_params )
    logprior += logprior_removalf_1( keeping_prob_params[0], logprior_removalf_1_params )
    logprior += logprior_removalf_2( keeping_prob_params[1], logprior_removalf_2_params ) 
    #Fit RV
    if inputs['fit_RV']:
        rv = parameters[-1]
        logprior += logprior_rv( rv, logprior_rv_params )
    else:
        rv = rv_fixed
    #
    # Likelihood evaluation
    #
    from numpy import nan
    if isfinite(logprior):
        # Round age and metallicity
        mh = SIESTAmodules.MISC.Round_to_Ref(raw_mh,mh_list)
        logage = SIESTAmodules.MISC.Round_to_Ref(raw_logage,age_list)
        #Filename
        filename = 'MH{:.{precMH}f}/logAge{:.{precAge}f}'.format(mh,logage,
                                                                precAge=age_precision,precMH=mh_precision).replace('-','n').replace('.','d')
        # Import isochrone
        isochrone = read_csv('{}/{}.dat'.format(grid_path,filename),sep=',')
        # Sample synthetic CMD
        syntCMD = SIESTAmodules.SyntheticCMD.GenerateSyntCMD(isochrone,dm,av,rv, dav,
                                                            RNuniform,RNnormal,
                                                            IsoInterpFun,
                                                            extinction_law_coeffs,
                                                            DisplaceMagFun,
                                                            log_teff_label,
                                                            phot_lim, removal_band,
                                                            mini_label,
                                                            binary_prob_params,binary_min_mass_fraction,
                                                            band_list,color_list,
                                                            error_functions,
                                                            keeping_prob_params,
                                                            inc_label,inc_angles,
                                                            extra_columns=extra_columns)
        #Hess diagram
        HessSyn = histogramdd( syntCMD[iso_fit_columns].astype(float).to_numpy(), bins = inputs['bin_number'], range = inputs['bin_range'] )
        HessSyn = HessSyn/npsum(HessSyn)*cluster_size_eff
        #Log likelihood
        loglike = SIESTAmodules.MCMCsampling.logLikelihood(HessObs,HessSyn,Weights)
        #Visible binary Fraction
        BinFvis = sum( syntCMD['IsBinary'] )/len(syntCMD)
    else:
         loglike = 0 
         BinFvis = nan
    #
    return logprior + loglike , BinFvis, dav


if __name__ == '__main__':
    #
    # Basic parallelization parameters
    #
    #Set number of threads to 1
    from os import environ
    environ["OMP_NUM_THREADS"] = "1"
    #Force parallelization paradigm
    from multiprocessing import set_start_method
    set_start_method('fork')
    #
    # Import data
    #
    #Project name
    from sys import argv
    project_name =  argv[1]
    path = 'projects/{}'.format(project_name)
    #Input dictionary
    from pickle import load
    with open('{}/inputs.pkl'.format(path),'rb') as pkl_file: inputs = load(pkl_file)
    #Observational Hess diagram
    from numpy import load
    HessObs = load(path+'/HessObserved.npy')
    #Weights
    Weights = load(path+'/Weights.npy')
    #
    # Parameters for synthetic populations
    #
    import SIESTAmodules
    #Interpolation recipe
    if inputs['inclination'] == None:
            IsoInterpFun = SIESTAmodules.SyntheticCMD.InterpolateStarsNoRot
    else: 
        IsoInterpFun = SIESTAmodules.SyntheticCMD.InterpolateStarsRot
    #CMD displacement function
    from pandas import read_csv
    extinction_law_coeffs = read_csv(inputs['extinction_law_file'],sep='\t',index_col=0,comment='#')
    extinction_law_coeffs = extinction_law_coeffs.rename(columns=inputs['bands_obs_iso'])
    log_teff_label = inputs['log_effective_temperature']
    DisplaceMagFun = SIESTAmodules.MISC.DisplaceMagnitudeFunction( inputs['extinction_law_type'] )
    #Photometric limit
    phot_lim = inputs['phot_lim']
    phot_lim_extra = 1
    #Band for stellar removal
    removal_band = inputs['band_for_removal_iso']
    #Binary minimum mass fraction
    binary_min_mass_fraction = inputs['binary_min_mass_fraction']
    #Isocrhone mass labels
    mini_label = inputs['initial_mass_iso']
    #List of bands and colors of the isochrone
    band_list = inputs['band_list_iso']
    band_num = len(band_list)
    color_list = inputs['color_fit_iso']
    mag_list = inputs['mag_fit_iso']
    iso_fit_columns = color_list + mag_list
    #Error function
    error_functions = inputs['error_functions']
    #Inclination angles/label
    inc_label = inputs['inclination']
    inc_angles = inputs['inc_angles']
    #Age list and metalicity list
    grid_path = inputs['grid_path'].replace('\\','/')
    _,mh_list,_,age_list = SIESTAmodules.MISC.GetAgeMetList( grid_path )
    #Age and metallicity grid precision
    age_precision = inputs['log_age_prec']
    mh_precision =  inputs['mh_prec']
    #Cluster size
    cluster_size_eff = inputs['cluster_size_eff']
    #Additional columns for synthetic CMD interpolation
    extra_columns = [inputs['log_effective_temperature']]+inputs['additional_stellar_parameters']
    #
    # Starting walker positions
    #
    #Walker number
    walker_number = inputs['walker_num']
    #Parameter number ( 4 for isoc. + 1 for differential reddening + 2 for binaries + 2 for stellar removal + RV if asked for)
    parameter_number = 4 + 1 + 2 + 2 
    if inputs['fit_RV']: parameter_number +=1
    #Check if walker number is larger than the mininum recomended value
    if walker_number<2*parameter_number:
        print('WARNING!')
        print('Selected walker number {} is smaller than twice the number of parameters (2*{})'.format(walker_number,parameter_number))
        print('Increasing the number of walkers to {} instead'.format(2*parameter_number))
        walker_number = 2*parameter_number
    #Random noise
    from numpy.random import uniform
    from numpy import repeat,array,abs
    delta = [ 10**(-age_precision)*3,10**(-mh_precision)*3 ] + [0.05]*(parameter_number-2) 
    walker_dispersion = uniform(  [-d for d in delta], delta , size=[walker_number, parameter_number] )
    starting_walker =  [ inputs['starting_{}'.format(p)] for p in ['logage','mh','dm','av'] ] + [ 0.05 ] + inputs['binary_function_params'] + inputs['removal_function_params'] 
    if inputs['fit_RV']:
        starting_walker += [inputs['RV_value']] 
    else:
        rv_fixed = inputs['RV_value']
    starting_walker = repeat(array(starting_walker),walker_number).reshape(parameter_number,walker_number).T + walker_dispersion
    #
    # Prior selection
    #
    logprior_age = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['logage_prior'][0]) ; logprior_age_params = inputs['logage_prior'][1:]
    logprior_mh  = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['mh_prior'][0]) ; logprior_mh_params = inputs['mh_prior'][1:]
    logprior_dm  = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['dm_prior'][0]) ; logprior_dm_params = inputs['dm_prior'][1:]
    logprior_av = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['av_prior'][0]) ; logprior_ext_params = inputs['av_prior'][1:]
    logprior_dAVfrac = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['dav_av_prior'][0]) ; logprior_dAVfrac_params = inputs['dav_av_prior'][1:]
    #
    from numpy import inf
    logprior_binf_1 = SIESTAmodules.MISC.logGaussianTrunc ; logprior_binf_1_params = [ inputs['binary_function_params'][0] , inputs['binary_function_err'][0] , 0, inf ]
    logprior_binf_2 = SIESTAmodules.MISC.logGaussianTrunc ; logprior_binf_2_params = [ inputs['binary_function_params'][1] , inputs['binary_function_err'][1] , 0, inf ]
                                                                                       
    logprior_removalf_1 = SIESTAmodules.MISC.logGaussianTrunc ; logprior_removalf_1_params = [ inputs['removal_function_params'][0], inputs['removal_function_error'][0] , -inf, inf ]
    logprior_removalf_2 = SIESTAmodules.MISC.logGaussianTrunc ; logprior_removalf_2_params = [ inputs['removal_function_params'][1], inputs['removal_function_error'][1] , 0, inf ]
    #
    if inputs['fit_RV']:
        logprior_rv = SIESTAmodules.MCMCsampling.logPriorSelection(inputs['rv_prior'][0])
        logprior_rv_params =inputs['rv_prior'][1:]

    #
    # MCMC sampling
    #
    from multiprocessing import Pool
    from  emcee import EnsembleSampler
    from emcee.moves import DESnookerMove,DEMove,StretchMove
    from emcee.backends import HDFBackend
    from os.path import exists
    from os import remove
    from sys import exit
    from pandas import read_csv
    from numpy import sum as npsum
    from fast_histogram import histogramdd
    from numpy import isfinite
    from numpy import seterr, mean, all,zeros,concatenate
    #Supress errors
    seterr(invalid='ignore')
    # Random numbers
    RNuniform,RNnormal  = SIESTAmodules.SyntheticCMD.RandomNumberGenerator(inputs['initial_size'], band_num)
    #Backend for saving results
    backend_file = '{}/backend.h5'.format(path)
    if exists(backend_file):
        #Warn the user about an existing backeng file and question if they want to delete it
        print('A MCMC sampler already exists for this project...')
        print('\t 1 Delete it and start a new chain')
        print('\t 2 Abort MCMC sampling')
        answer = int(input('Answer: '))
        #Check if we want to delete it
        if answer == 1:
            #Delete backend file
            remove(backend_file)
            #Create a new   one
            backend = HDFBackend(backend_file)
        elif answer == 2: exit()
        else: 
            print('Choose a valid option!')
            exit()
    else:
        #Create a new one
        backend = HDFBackend(backend_file)
    #Create Pool for parallel processing
    with Pool() as pool:
        #Create sampler
        #if inputs['fit_RV']:
        #    posterior_fun = logPosterior_fitRV
        #else:
        #    posterior_fun = logPosterior_noRV
        sampler = EnsembleSampler(walker_number, parameter_number,
                                  logPosterior,
                                  backend=backend,
                                  #moves = KDEMove(),
                                  #moves = StretchMove(a=inputs['stretch_scale_param']),
                                  #moves =  [ (DESnookerMove(), 0.10), (DEMove(), 0.81), (DEMove(gamma0=1.0), 0.09)],
                                  moves =  [ (StretchMove(a=inputs['stretch_scale_param']), 0.80), (DESnookerMove(), 0.10), (DEMove(gamma0=1.0), 0.10)],
                                  pool=pool,
                                  blobs_dtype = [('BinFvis',float),('dAV',float)])
        #Index and auto correlation time
        tauOld = zeros(parameter_number)
        tauAll = zeros(parameter_number)
        index = 1
        #Convergence
        max_delta_tau = inputs['max_autocorr_variation'] 
        min_chain_lenght = inputs['min_chain_lenght'] 
        #par_label = ['logage','mh','DM','ext','binf1','binf2','rmvf1','rmvf2'] + [ 'nui{}'.format(b) for b in band_list ] 
        par_label = ['logage','mh','DM','AV ','dAV/AV','binf1','binf2','rmvf1','rmvf2'] #+ [ 'nui{}'.format(b) for b in band_list ] 
        if inputs['fit_RV']: par_label += ['RV']
        #Start samples
        for sample in sampler.sample(starting_walker , iterations=inputs['max_iterations'], progress=True):
            #Check for convergence every 100 steps
            if sampler.iteration %100: 
                continue
            #Autocorrelation time
            tau = sampler.get_autocorr_time(tol=0)
            #Save autocorrelation time
            from numpy import save
            tauAll = concatenate([tauAll,tau])
            save( path+'/autocorr_time.npy',tauAll.reshape(index+1,parameter_number) )
            #Acceptance fraction
            af = mean(sampler.acceptance_fraction)
            if index > 1:
                #Autocorrelation fraction variation
                delta_tau = abs(tau-tauOld)/tauOld
                converged_delta = delta_tau <= max_delta_tau
                #Chain size 
                chain_size =  index*100/tau
                converged_size = chain_size >= min_chain_lenght + 2 #Two for the burn-in phase, which will be discarded
                # Interact with user
                print('************************************************************')
                print('                     Convergence report                     ')
                print('Iteration #{}'.format(index*100) )
                print('Acceptance fraction: {:.4g}%'.format(af*100))
                print('ACT: autocorrelation time')
                print('dACT: absolute relative ACT variation')
                print('RCS: relative chain size (to ACT)')
                print('You may check the ChainAnalysis Notebook for partial results')
                print('************************************************************')
                print('\t{}\t{}\t{}\t{}'.format('ACT','dACT','RCS','Converged?'))
                print('{}\t-\t{}\t{}+2\t-'.format('Target',max_delta_tau,min_chain_lenght))  
                for i in range(0,parameter_number):
                    print('{}\t{:.1f}\t{:.2g}\t{:.0f}\t{}'.format(par_label[i],tau[i],delta_tau[i],chain_size[i],converged_delta[i]&converged_size[i])  )
                print('************************************************************')
                #Convergence
                if all(converged_delta) & all(converged_size): break
            else:
                print('************************************************************')
                print('                     Convergence report                     ')
                print('Iteration #{}'.format(index*100) )
                print('Acceptance fraction: {:.4g}%'.format(af*100))
                print('************************************************************')
            #Advance index
            index += 1
            tauOld = tau
        #Final message
        print('')
        print('All done! Check the ChainAnalysis Notebook to see your results')


            
            
         
        





    


