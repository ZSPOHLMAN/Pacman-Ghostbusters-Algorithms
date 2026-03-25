# factorOperations.py
# -------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).

from typing import List
from bayesNet import Factor
import functools
from util import raiseNotDefined

def joinFactorsByVariableWithCallTracking(callTrackingList=None):


    def joinFactorsByVariable(factors: List[Factor], joinVariable: str):
        """
        Input factors is a list of factors.
        Input joinVariable is the variable to join on.

        This function performs a check that the variable that is being joined on 
        appears as an unconditioned variable in only one of the input factors.

        Then, it calls your joinFactors on all of the factors in factors that 
        contain that variable.

        Returns a tuple of 
        (factors not joined, resulting factor from joinFactors)
        """

        if not (callTrackingList is None):
            callTrackingList.append(('join', joinVariable))

        currentFactorsToJoin =    [factor for factor in factors if joinVariable in factor.variablesSet()]
        currentFactorsNotToJoin = [factor for factor in factors if joinVariable not in factor.variablesSet()]

        # typecheck portion
        numVariableOnLeft = len([factor for factor in currentFactorsToJoin if joinVariable in factor.unconditionedVariables()])
        vars_on_left = [factor for factor in currentFactorsToJoin if joinVariable in factor.unconditionedVariables()]
        if numVariableOnLeft > 1:
            print("Factor failed joinFactorsByVariable typecheck: ", vars_on_left)
            raise ValueError("The joinBy variable can only appear in one factor as an \nunconditioned variable. \n" +  
                               "joinVariable: " + str(joinVariable) + "\n" +
                               ", ".join(map(str, [factor.unconditionedVariables() for factor in currentFactorsToJoin])))
        
        joinedFactor = joinFactors(currentFactorsToJoin)
        return currentFactorsNotToJoin, joinedFactor

    return joinFactorsByVariable

joinFactorsByVariable = joinFactorsByVariableWithCallTracking()

########### ########### ###########
########### QUESTION 2  ###########
########### ########### ###########

def joinFactors(factors: List[Factor]):
    """
    Input factors is a list of factors.  
    
    You should calculate the set of unconditioned variables and conditioned 
    variables for the join of those factors.

    Return a new factor that has those variables and whose probability entries 
    are product of the corresponding rows of the input factors.

    You may assume that the variableDomainsDict for all the input 
    factors are the same, since they come from the same BayesNet.

    joinFactors will only allow unconditionedVariables to appear in 
    one input factor (so their join is well defined).

    Hint: Factor methods that take an assignmentDict as input 
    (such as getProbability and setProbability) can handle 
    assignmentDicts that assign more variables than are in that factor.

    Useful functions:
    Factor.getAllPossibleAssignmentDicts
    Factor.getProbability
    Factor.setProbability
    Factor.unconditionedVariables
    Factor.conditionedVariables
    Factor.variableDomainsDict
    """

    # typecheck portion
    setsOfUnconditioned = [set(factor.unconditionedVariables()) for factor in factors]
    if len(factors) > 1:
        intersect = functools.reduce(lambda x, y: x & y, setsOfUnconditioned)
        if len(intersect) > 0:
            print("Factor failed joinFactors typecheck: ", intersect)
            raise ValueError("unconditionedVariables can only appear in one factor. \n"
                    + "unconditionedVariables: " + str(intersect) + 
                    "\nappear in more than one input factor.\n" + 
                    "Input factors: \n" +
                    "\n".join(map(str, factors)))


    
    "*** YOUR CODE HERE ***"
    factors_list = list(factors)
    # Get all variables that appear in any factor
    all_vars = set()
    for factor in factors_list:
        all_vars.update(factor.variablesSet())
    
    # For each variable, determine if it should be conditioned in the result
    # A variable is conditioned if it appears as conditioned in ALL factors that contain it
    # Otherwise, it's unconditioned
    final_conditioned = set()
    final_unconditioned = set()
    
    for var in all_vars:
        # Find all factors that contain this variable
        factors_with_var = [f for f in factors_list if var in f.variablesSet()]
        
        # Check if var is conditioned in all factors that contain it
        is_conditioned_in_all = True
        for factor in factors_with_var:
            if var not in factor.conditionedVariables():
                is_conditioned_in_all = False
                break
        
        if is_conditioned_in_all and len(factors_with_var) > 0:
            final_conditioned.add(var)
        else:
            final_unconditioned.add(var)
    
    # Create the new factor with the combined variable sets
    new_factor = Factor(final_unconditioned, final_conditioned, factors_list[0].variableDomainsDict())
    
    # Iterate over all possible assignments to all variables in the new factor
    for assignment in new_factor.getAllPossibleAssignmentDicts():
        # Compute product of probabilities from each factor
        prob = 1.0
        for factor in factors_list:
            prob *= factor.getProbability(assignment)
        new_factor.setProbability(assignment, prob)
    
    return new_factor
    "*** END YOUR CODE HERE ***"
    ####### ########### ###########
########### QUESTION 3  ###########
########### ########### ###########

def eliminateWithCallTracking(callTrackingList=None):

    def eliminate(factor: Factor, eliminationVariable: str):
        """
        Input factor is a single factor.
        Input eliminationVariable is the variable to eliminate from factor.
        eliminationVariable must be an unconditioned variable in factor.
        
        You should calculate the set of unconditioned variables and conditioned 
        variables for the factor obtained by eliminating the variable
        eliminationVariable.

        Return a new factor where all of the rows mentioning
        eliminationVariable are summed with rows that match
        assignments on the other variables.

        Useful functions:
        Factor.getAllPossibleAssignmentDicts
        Factor.getProbability
        Factor.setProbability
        Factor.unconditionedVariables
        Factor.conditionedVariables
        Factor.variableDomainsDict
        """
        # autograder tracking -- don't remove
        if not (callTrackingList is None):
            callTrackingList.append(('eliminate', eliminationVariable))

        # typecheck portion
        if eliminationVariable not in factor.unconditionedVariables():
            print("Factor failed eliminate typecheck: ", factor)
            raise ValueError("Elimination variable is not an unconditioned variable " \
                            + "in this factor\n" + 
                            "eliminationVariable: " + str(eliminationVariable) + \
                            "\nunconditionedVariables:" + str(factor.unconditionedVariables()))
        
        if len(factor.unconditionedVariables()) == 1:
            print("Factor failed eliminate typecheck: ", factor)
            raise ValueError("Factor has only one unconditioned variable, so you " \
                    + "can't eliminate \nthat variable.\n" + \
                    "eliminationVariable:" + str(eliminationVariable) + "\n" +\
                    "unconditionedVariables: " + str(factor.unconditionedVariables()))

        
        "*** YOUR CODE HERE ***"
        # Get the current sets of variables
        # Convert to sets for set operations
        old_unconditioned = set(factor.unconditionedVariables())
        old_conditioned = set(factor.conditionedVariables())
        
        # Remove the elimination variable from unconditioned variables
        new_unconditioned = old_unconditioned - {eliminationVariable}
        
        # Conditioned variables remain the same (elimination doesn't affect conditioned vars)
        new_conditioned = old_conditioned
        
        # Create the new factor
        new_factor = Factor(new_unconditioned, new_conditioned, factor.variableDomainsDict())
        
        # Get all possible assignments for the new factor's variables
        # We need to sum over all values of the elimination variable
        for assignment in new_factor.getAllPossibleAssignmentDicts():
            # Sum over all possible values of the elimination variable
            total_prob = 0.0
            for elim_value in factor.variableDomainsDict()[eliminationVariable]:
                # Create a full assignment that includes the elimination variable
                full_assignment = assignment.copy()
                full_assignment[eliminationVariable] = elim_value
                total_prob += factor.getProbability(full_assignment)
            new_factor.setProbability(assignment, total_prob)
        
        return new_factor
        "*** END YOUR CODE HERE ***"
    return eliminate

eliminate = eliminateWithCallTracking()

